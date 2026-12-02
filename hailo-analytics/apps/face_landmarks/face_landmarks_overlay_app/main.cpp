/**
 * @file main.cpp
 * @brief Face landmarks with the inference results burned into every encoded stream as an overlay.
 *
 * The face detection + landmarks AI runs on the AI stream (sink2, 1920x1080). Its results
 * are attached to each vision stream (sink0 4K@30fps, sink1 720p@30fps) by a SyncAggregatorStage,
 * drawn by an OverlayStage, then encoded and sent over UDP.
 *
 *   frontend --sink2--> tiling -> landmarks -> results_tee ------------------+--------------+
 *                                                                            | (sub)        | (sub)
 *   frontend --sink0--> input_sink0 -> aggregator_sink0 <--------------------+              |
 *                         -> persist_sink0 -> overlay_sink0 -> enc_sink0 -> udp_sink0       |
 *   frontend --sink1--> input_sink1 -> aggregator_sink1 <-----------------------------------+
 *                         -> persist_sink1 -> overlay_sink1 -> enc_sink1 -> udp_sink1
 *
 * The aggregator pairs frames by ISP timestamp and passes vision frames without a matching AI result
 * through, which happens when the AI stream runs at a lower frame rate (e.g. 15fps) or a result is
 * late. The PersistStage then re-attaches the most recent results so the overlay does not flicker.
 *
 * The AI configuration is taken from the profile active at startup; runtime profile switching is not
 * handled by this example.
 */
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include <cxxopts/cxxopts.hpp>
#include <tl/expected.hpp>
#include <media_library/media_library.hpp>

#include "face_landmarks_pipeline_builder.hpp"
#include "media_library_factory.hpp"
#include "media_library/signal_utils.hpp"
#include "hailo_analytics/analytics/face_landmarks.hpp"
#include "hailo_analytics/analytics/tiling.hpp"
#include "hailo_analytics/analytics/vision.hpp"
#include "hailo_analytics/logger/hailo_analytics_logger.hpp"
#include "hailo_analytics/pipeline/ai/persist_stage.hpp"
#include "hailo_analytics/pipeline/core/pipeline.hpp"
#include "hailo_analytics/pipeline/core/pipeline_builder.hpp"
#include "hailo_analytics/pipeline/cropping/sync_aggregator_stage.hpp"
#include "hailo_analytics/pipeline/overlay/overlay_stage.hpp"
#include "hailo_analytics/pipeline/routing/tee_stage.hpp"
#include "hailo_analytics/pipeline/sources/frontend_stage.hpp"
#include "hailo_analytics/utils/profile_utils.hpp"

using hailo_analytics::pipeline::AppStatus;
using hailo_analytics::pipeline::PipelineBuilder;
using hailo_analytics::pipeline::PipelinePtr;
using hailo_analytics::pipeline::StageType;

namespace
{

constexpr const char *APP_NAME = "face_landmarks_overlay_app";
constexpr const char *MEDIALIB_CONFIG_PATH = "/etc/imaging/cfg/medialib_configs/face_landmarks_medialib_config.json";

constexpr const char *FRONTEND_STAGE = "frontend";
constexpr const char *TILING_PIPELINE = "tiling_pipeline";
constexpr const char *LANDMARKS_PIPELINE = "landmarks_pipeline";
constexpr const char *RESULTS_TEE_STAGE = "results_tee";

constexpr const char *AI_STREAM = "sink2";
const std::vector<std::string> OVERLAY_STREAMS = {"sink0", "sink1"};

constexpr int EXIT_OK = 0;
constexpr int EXIT_FAILURE_CODE = 1;
constexpr int DEFAULT_TIMEOUT_SECONDS = 60;
constexpr int DEFAULT_UDP_BASE_PORT = 5000;

// Run landmarks on every AI frame. Skipping frames would leave every other AI result with face boxes
// but no landmarks, and the overlay would blink the landmarks on and off.
constexpr size_t LANDMARKS_EVERY_X_FRAMES = 1;

constexpr size_t RESULTS_TEE_QUEUE_SIZE = 3;

// Leaky input queue in front of each aggregator, so a slow AI result drops vision frames here
// instead of blocking the frontend.
constexpr size_t INPUT_QUEUE_SIZE = 5;

// Each vision frame waits in the aggregator until the AI result with the same or a newer timestamp
// arrives, so the vision streams are delayed by roughly the AI latency. If no result arrives within
// the timeout, the frame is sent on without results.
constexpr size_t AGGREGATOR_MAIN_QUEUE_SIZE = 6;
constexpr size_t AGGREGATOR_SUB_QUEUE_SIZE = 3;
constexpr int AGGREGATOR_RESULTS_PER_FRAME = 1;
constexpr std::chrono::milliseconds AGGREGATOR_SYNC_TIMEOUT{300};

// Bounds how long the last AI result keeps being drawn on frames that have no result of their own,
// which covers an AI stream at half the vision frame rate and an occasional dropped AI frame.
constexpr size_t PERSIST_EXPIRATION_FRAMES = 4;
constexpr size_t PERSIST_QUEUE_SIZE = 3;

constexpr size_t OVERLAY_QUEUE_SIZE = 3;

// The detector also finds persons, vehicles and license plates; only faces carry landmarks, so only
// faces are drawn. The ID comes from the detector's label map (common::hailo_yolov8n).
constexpr int FACE_CLASS_ID = 3;

// Drawing all 468 face mesh points costs more than a frame interval on 4K, so only key points are
// drawn: eye corners (33, 133, 362, 263) and nose (1, 4, 5).
const std::unordered_set<size_t> KEY_LANDMARK_INDICES = {33, 133, 362, 263, 1, 4, 5};

struct AppArguments
{
    int timeout_seconds = DEFAULT_TIMEOUT_SECONDS;
    std::string medialib_config_path = MEDIALIB_CONFIG_PATH;
    std::string profile_name;
    std::string host_ip = hailo_analytics::analytics::vision::get_default_host_ip();
    int udp_base_port = DEFAULT_UDP_BASE_PORT;
    bool use_medialib_service = false;
};

struct AiPipelines
{
    PipelinePtr tiling;
    PipelinePtr landmarks;
};

struct BranchNames
{
    std::string input;
    std::string aggregator;
    std::string persist;
    std::string overlay;
    std::string output;

    explicit BranchNames(const std::string &stream_id)
        : input("input_" + stream_id), aggregator("aggregator_" + stream_id), persist("persist_" + stream_id),
          overlay("overlay_" + stream_id), output("output_" + stream_id)
    {
    }
};

std::mutex g_stop_mutex;
std::condition_variable g_stop_cv;
std::atomic<bool> g_stop_requested{false};

cxxopts::Options build_arg_parser()
{
    cxxopts::Options options(APP_NAME, "Face landmarks with an OSD overlay on every encoded stream");
    // clang-format off
    options.add_options()
        ("h,help", "Show this help")
        ("t,timeout", "Time to run in seconds",
            cxxopts::value<int>()->default_value(std::to_string(DEFAULT_TIMEOUT_SECONDS)))
        ("c,config-file-path", "Media library configuration path",
            cxxopts::value<std::string>()->default_value(MEDIALIB_CONFIG_PATH))
        ("a,profile", "Profile name", cxxopts::value<std::string>()->default_value(""))
        ("o,host-ip", "Host IP address for UDP output",
            cxxopts::value<std::string>()->default_value(hailo_analytics::analytics::vision::get_default_host_ip()))
        ("u,udp-port", "UDP base port; sinkN streams to base + 2*N (sink0: 5000, sink1: 5002)",
            cxxopts::value<int>()->default_value(std::to_string(DEFAULT_UDP_BASE_PORT)))
        (apps::utils::USE_MEDIALIB_SERVICE_OPTION,
            "Connect to media_library_service instead of hosting the media library in this process",
            cxxopts::value<bool>()->default_value("false"));
    // clang-format on
    return options;
}

tl::expected<AppArguments, int> parse_arguments(int argc, char *argv[])
{
    cxxopts::Options options = build_arg_parser();
    cxxopts::ParseResult result = options.parse(argc, argv);

    if (result.count("help"))
    {
        std::cout << options.help() << std::endl;
        return tl::make_unexpected(EXIT_OK);
    }
    if (!result.unmatched().empty())
    {
        std::cerr << "Error: Unrecognized argument: " << result.unmatched().front() << std::endl;
        return tl::make_unexpected(EXIT_FAILURE_CODE);
    }

    AppArguments arguments;
    arguments.timeout_seconds = result["timeout"].as<int>();
    arguments.medialib_config_path = result["config-file-path"].as<std::string>();
    arguments.profile_name = result["profile"].as<std::string>();
    arguments.host_ip = result["host-ip"].as<std::string>();
    arguments.udp_base_port = result["udp-port"].as<int>();
    arguments.use_medialib_service = result[apps::utils::USE_MEDIALIB_SERVICE_OPTION].as<bool>();
    return arguments;
}

bool verify_frontend_streams(const MediaLibraryInterfacePtr &media_library)
{
    auto output_streams = media_library->get_frontend_output_streams();
    if (!output_streams.has_value())
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to get frontend output streams");
        return false;
    }

    std::vector<std::string> required_streams = OVERLAY_STREAMS;
    required_streams.emplace_back(AI_STREAM);
    for (const std::string &stream_id : required_streams)
    {
        bool found = false;
        for (const frontend_output_stream_t &stream : output_streams.value())
        {
            if (stream.id != stream_id)
            {
                continue;
            }
            found = true;
            HAILO_ANALYTICS_LOG_INFO("Stream {}: {}x{}@{}fps", stream.id, stream.width, stream.height,
                                     stream.target_fps);
        }
        if (!found)
        {
            HAILO_ANALYTICS_LOG_ERROR("Frontend does not provide required stream {}", stream_id);
            return false;
        }
    }
    return true;
}

tl::expected<AiPipelines, AppStatus> create_ai_pipelines(const MediaLibraryInterfacePtr &media_library,
                                                         bool use_hailort_service)
{
    auto tiling_config = face_landmarks_app::default_tiling_config();
    tiling_config.detection_config.ai_config.use_hailort_service = use_hailort_service;
    auto tiling_pipeline =
        hailo_analytics::analytics::tiling::generate_tiling_detection_pipeline(TILING_PIPELINE, tiling_config);
    if (!tiling_pipeline.has_value())
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to create tiling pipeline");
        return tl::make_unexpected(tiling_pipeline.error());
    }

    auto current_profile = media_library->get_current_profile();
    if (!current_profile.has_value())
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to get current profile");
        return tl::make_unexpected(AppStatus::MEDIA_LIBRARY_ERROR);
    }
    auto landmarks_config = face_landmarks_app::default_landmarks_config(current_profile.value());
    landmarks_config.landmarks_config.ai_config.use_hailort_service = use_hailort_service;
    landmarks_config.bbox_crop_config.crop_every_x_frames = LANDMARKS_EVERY_X_FRAMES;
    auto landmarks_pipeline = hailo_analytics::analytics::face_landmarks::generate_bbox_landmarks_pipeline(
        LANDMARKS_PIPELINE, landmarks_config);
    if (!landmarks_pipeline.has_value())
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to create landmarks pipeline");
        return tl::make_unexpected(landmarks_pipeline.error());
    }

    return AiPipelines{tiling_pipeline.value(), landmarks_pipeline.value()};
}

/**
 * Adds input -> aggregator -> persist -> overlay -> (encoder -> UDP) for one vision stream and connects
 * it to the frontend stream and to the AI results.
 */
AppStatus add_overlay_branch(PipelineBuilder &builder, const MediaLibraryInterfacePtr &media_library,
                             const std::string &stream_id, const AppArguments &arguments)
{
    namespace routing = hailo_analytics::pipeline::routing;
    namespace cropping = hailo_analytics::pipeline::cropping;
    namespace ai = hailo_analytics::pipeline::ai;
    namespace overlay = hailo_analytics::pipeline::overlay;
    namespace vision = hailo_analytics::analytics::vision;

    const BranchNames names(stream_id);

    auto input_stage = routing::TeeStageBuild::create()
                           .set_stage_name(names.input)
                           .set_queue_size(INPUT_QUEUE_SIZE)
                           .set_leaky_opt(true)
                           .buildptr();

    // An aggregator inlet name must match the name of the stage that feeds it.
    auto aggregator_stage = cropping::SyncAggregatorStageBuild::create()
                                .set_stage_name(names.aggregator)
                                .set_static_subframes_opt(AGGREGATOR_RESULTS_PER_FRAME)
                                .set_main_inlet_name(names.input)
                                .set_main_queue_size(AGGREGATOR_MAIN_QUEUE_SIZE)
                                .set_main_leaky(false)
                                .set_sub_inlet_name(RESULTS_TEE_STAGE)
                                .set_sub_queue_size(AGGREGATOR_SUB_QUEUE_SIZE)
                                .set_sub_leaky(true)
                                .set_multiscale_opt(false)
                                .set_timeout_opt(AGGREGATOR_SYNC_TIMEOUT)
                                .buildptr();

    auto persist_stage = ai::PersistStageBuild::create()
                             .set_stage_name(names.persist)
                             .set_expiration_opt(PERSIST_EXPIRATION_FRAMES)
                             .set_queue_size_opt(PERSIST_QUEUE_SIZE)
                             .set_leaky_opt(false)
                             .buildptr();

    auto overlay_stage = overlay::OverlayStageBuild::create()
                             .set_stage_name(names.overlay)
                             .set_class_ids_to_draw({FACE_CLASS_ID})
                             .set_partial_landmarks(true)
                             .set_landmark_indices_to_draw(KEY_LANDMARK_INDICES)
                             .set_queue_size(OVERLAY_QUEUE_SIZE)
                             .set_leaky_opt(false)
                             .buildptr();

    vision::vision_output_config_t output_config =
        vision::base_vision_output_config(stream_id, arguments.udp_base_port);
    output_config.udp_config.host = arguments.host_ip;
    auto output_pipeline =
        vision::generate_vision_output_pipeline(media_library, stream_id, names.output, output_config);
    if (!output_pipeline.has_value())
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to create encoder output for {}", stream_id);
        return output_pipeline.error();
    }

    builder.add_stage(input_stage)
        .add_stage(aggregator_stage)
        .add_stage(persist_stage)
        .add_stage(overlay_stage)
        .add_stage(output_pipeline.value(), StageType::SINK)
        .connect_frontend(FRONTEND_STAGE, stream_id, names.input)
        .connect(names.input, names.aggregator)
        .connect(RESULTS_TEE_STAGE, names.aggregator)
        .connect(names.aggregator, names.persist)
        .connect(names.persist, names.overlay)
        .connect(names.overlay, names.output);

    return AppStatus::SUCCESS;
}

tl::expected<PipelinePtr, AppStatus> create_pipeline(const MediaLibraryInterfacePtr &media_library,
                                                     const AppArguments &arguments)
{
    if (!verify_frontend_streams(media_library))
    {
        return tl::make_unexpected(AppStatus::CONFIGURATION_ERROR);
    }

    auto frontend_stage =
        hailo_analytics::pipeline::sources::FrontendStageBuild::create().set_stage_name(FRONTEND_STAGE).buildptr();
    AppStatus frontend_status = frontend_stage->configure(media_library);
    if (frontend_status != AppStatus::SUCCESS)
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to configure frontend stage");
        return tl::make_unexpected(frontend_status);
    }

    auto ai_pipelines = create_ai_pipelines(media_library, arguments.use_medialib_service);
    if (!ai_pipelines.has_value())
    {
        return tl::make_unexpected(ai_pipelines.error());
    }

    // Each branch gets its own copy of the result ROI, because an aggregator moves the detections it
    // consumes off that ROI. The detection objects themselves are shared and only read downstream.
    auto results_tee_stage = hailo_analytics::pipeline::routing::TeeStageBuild::create()
                                 .set_stage_name(RESULTS_TEE_STAGE)
                                 .set_queue_size(RESULTS_TEE_QUEUE_SIZE)
                                 .set_leaky_opt(false)
                                 .buildptr();

    PipelineBuilder builder;
    builder.add_stage(frontend_stage, StageType::SOURCE)
        .add_stage(ai_pipelines->tiling)
        .add_stage(ai_pipelines->landmarks)
        .add_stage(results_tee_stage)
        .connect_frontend(FRONTEND_STAGE, AI_STREAM, TILING_PIPELINE)
        .connect(TILING_PIPELINE, LANDMARKS_PIPELINE)
        .connect(LANDMARKS_PIPELINE, RESULTS_TEE_STAGE);

    for (const std::string &stream_id : OVERLAY_STREAMS)
    {
        AppStatus branch_status = add_overlay_branch(builder, media_library, stream_id, arguments);
        if (branch_status != AppStatus::SUCCESS)
        {
            return tl::make_unexpected(branch_status);
        }
    }

    return builder.build(APP_NAME, true);
}

tl::expected<MediaLibraryInterfacePtr, AppStatus> configure_media_library(const AppArguments &arguments)
{
    auto media_library =
        apps::utils::create_media_library(arguments.use_medialib_service, arguments.medialib_config_path);
    if (!media_library.has_value())
    {
        return tl::make_unexpected(AppStatus::MEDIA_LIBRARY_ERROR);
    }
    if (arguments.profile_name.empty())
    {
        return media_library.value();
    }
    if (hailo_analytics::utils::set_initial_profile(media_library.value(), arguments.profile_name) !=
        MEDIA_LIBRARY_SUCCESS)
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to set profile {}", arguments.profile_name);
        media_library.value()->shutdown();
        return tl::make_unexpected(AppStatus::CONFIGURATION_ERROR);
    }
    return media_library.value();
}

void wait_for_stop(int timeout_seconds)
{
    std::unique_lock<std::mutex> lock(g_stop_mutex);
    g_stop_cv.wait_for(lock, std::chrono::seconds(timeout_seconds), [] { return g_stop_requested.load(); });
}

int run_pipeline(const MediaLibraryInterfacePtr &media_library, const AppArguments &arguments)
{
    auto pipeline = create_pipeline(media_library, arguments);
    if (!pipeline.has_value())
    {
        return EXIT_FAILURE_CODE;
    }

    if ((*pipeline)->start() != AppStatus::SUCCESS)
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to start pipeline");
        (*pipeline)->stop();
        return EXIT_FAILURE_CODE;
    }
    HAILO_ANALYTICS_LOG_INFO("Started playing for {} seconds.", arguments.timeout_seconds);

    wait_for_stop(arguments.timeout_seconds);

    HAILO_ANALYTICS_LOG_INFO("Stopping.");
    if ((*pipeline)->stop() != AppStatus::SUCCESS)
    {
        HAILO_ANALYTICS_LOG_ERROR("Failed to stop pipeline cleanly");
        return EXIT_FAILURE_CODE;
    }
    return EXIT_OK;
}

int run_app(int argc, char *argv[])
{
    auto arguments = parse_arguments(argc, argv);
    if (!arguments.has_value())
    {
        return arguments.error();
    }

    signal_utils::SignalHandler signal_handler(false);
    signal_handler.register_threaded_signal_handler([](int /*signal*/) {
        HAILO_ANALYTICS_LOG_INFO("Stop requested.");
        {
            std::lock_guard<std::mutex> lock(g_stop_mutex);
            g_stop_requested = true;
        }
        g_stop_cv.notify_all();
    });

    auto media_library = configure_media_library(*arguments);
    if (!media_library.has_value())
    {
        return EXIT_FAILURE_CODE;
    }

    int exit_code = run_pipeline(*media_library, *arguments);
    (*media_library)->shutdown();
    return exit_code;
}

} // namespace

int main(int argc, char *argv[])
{
    try
    {
        return run_app(argc, argv);
    }
    catch (const std::exception &error)
    {
        std::cerr << "Error: " << error.what() << std::endl;
        return EXIT_FAILURE_CODE;
    }
}
