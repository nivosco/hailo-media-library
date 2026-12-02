=======================================
Face Landmarks Overlay Example
=======================================

Overview
========

``face_landmarks_overlay_app`` runs face detection and facial landmarks on the Hailo-15 and draws the results into
the video before it is encoded, so every encoded stream carries the face boxes and landmarks. Any video player can
show the result; no analytic viewer or metadata client is needed.

It is built from the same parts as the ``face_landmarks`` application (same models, same tiling and landmarks
configuration) and shows how to combine them with ``PipelineBuilder``, ``SyncAggregatorStage`` and
``OverlayStage``.

Pipeline
--------

The face landmarks Media Library configuration gives three frontend streams:

* ``sink0``: 3840×2160 at 30 FPS, encoded with the overlay
* ``sink1``: 1280×720 at 30 FPS, encoded with the overlay
* ``sink2``: 1920×1080, used for AI only. It runs at 30 FPS in the 1.13.0 configuration; a profile can lower it,
  for example to 15 FPS, and the example handles both.

.. code-block:: text

   frontend --sink2--> tiling -> landmarks -> results_tee ------------------+--------------+
                                                                            | (sub)        | (sub)
   frontend --sink0--> input_sink0 -> aggregator_sink0 <--------------------+              |
                         -> persist_sink0 -> overlay_sink0 -> enc_sink0 -> udp_sink0       |
   frontend --sink1--> input_sink1 -> aggregator_sink1 <-----------------------------------+
                         -> persist_sink1 -> overlay_sink1 -> enc_sink1 -> udp_sink1

1. **Tiling and detection** [DSP, NN core]: the 1080p AI frame is split into five tiles, the full frame and four
   overlapping quarters of 60% of the width and height each, and each tile is resized to 640×384. YOLOv8n
   (``hailo_yolov8n_384_640.hef``) detects persons, vehicles, faces and license plates in the tiles, and the results
   are merged back into one frame with NMS. Tiling lets the small detector find small, distant faces. Detection runs
   on every second AI frame (15 times per second with a 30 FPS AI stream).
2. **Tracking** [CPU]: the HailoRT tracker (Kalman filter) gives each object a tracking ID and predicts the boxes
   on the AI frames that detection skips, so every AI frame has boxes.
3. **Landmarks** [DSP, NN core]: each face is cropped and resized to 192×192, and the face landmarks model
   (``FACE_LANDMARKS_LITE``) runs on it. This runs on every AI frame, so the landmarks follow the face on every
   frame that is drawn.
4. **Results tee** [CPU]: the results are sent to one branch per encoded stream.
5. **Input** [CPU]: a small leaky queue in front of each aggregator. When the AI falls behind, vision frames are
   dropped here instead of stalling the camera.
6. **Sync aggregator** [CPU]: pairs each vision frame with the AI result of the same camera frame, by ISP
   timestamp, and copies the faces and landmarks onto it. The boxes and landmarks are normalized, so they fit any
   stream resolution with the same field of view.
7. **Persist** [CPU]: when the AI stream runs at a lower frame rate than the vision streams, or an AI result is
   late, some vision frames have no result of their own. This stage attaches the latest result to those frames,
   so the overlay does not flicker.
8. **Overlay** [CPU]: draws the face boxes, with their label, confidence and tracking ID, and key landmarks (eye
   corners and nose, ``KEY_LANDMARK_INDICES``) into the NV12 frame. Only faces are drawn (``FACE_CLASS_ID``); the
   other detected classes are ignored.
9. **Encoder and UDP** [encoder, CPU]: H.264 over RTP/UDP.

The code is in ``main.cpp``; the model and tiling settings come from ``../face_landmarks_pipeline_builder.cpp``.

Requirements
============

* A Hailo-15H board with the Vision Processor Software 1.13.0 image and a camera sensor, set up for the
  ``face_landmarks`` application.
* A Linux host connected to the board over Ethernet (by default the board is ``10.0.0.1`` and the host is
  ``10.0.0.2``), with GStreamer to view the streams.
* The Yocto SDK of the image, to build the application (see the cross-compilation guide in
  ``doc_sphinx/source/tools/cross_compile.rst``).

Build and Install
=================

The example uses only the Hailo AI Analytics library that is already in the 1.13.0 image, so only the application
binary is copied to the board.

.. code-block:: sh

   source /path/to/yocto-sdk/environment-setup-*

   cd hailo-analytics
   meson setup build --buildtype=release --prefix=/usr -Dplatform=15h -Dapps_install_dir=/home/root/apps \
       -Dbuild_case_studies=false -Dbuild_lpr=false -Dbuild_clip=false -Dbuild_webserver=false \
       -Dbuild_native=false -Dbuild_vlm_event_monitor=false -Dbuild_verification=false
   ninja -C build apps/face_landmarks/face_landmarks_overlay_app

   ssh root@10.0.0.1 mkdir -p /home/root/apps/face_landmarks/face_landmarks_overlay_app
   scp build/apps/face_landmarks/face_landmarks_overlay_app \
       root@10.0.0.1:/home/root/apps/face_landmarks/face_landmarks_overlay_app/

The application uses the models and post-processes that the image already installs for ``face_landmarks``.

Run
===

1. On the host, start a receiver for each stream you want to see. The 4K stream is on UDP port 5000 and the 720p
   stream on port 5002:

   .. code-block:: sh

      gst-launch-1.0 udpsrc port=5000 address=10.0.0.2 \
          ! application/x-rtp,encoding-name=H264 \
          ! rtpjitterbuffer mode=0 ! rtph264depay ! h264parse ! avdec_h264 \
          ! videoconvert ! fpsdisplaysink text-overlay=false sync=false

   Use ``port=5002`` for the 720p stream.

2. On the board, run the application:

   .. code-block:: sh

      ssh root@10.0.0.1
      cd /home/root/apps/face_landmarks/face_landmarks_overlay_app
      ./face_landmarks_overlay_app -t 300

   ``-t`` is the run time in seconds; stop earlier with Ctrl+C. At start-up the application logs the resolution and
   frame rate of ``sink0``, ``sink1`` and ``sink2``; it stops if one of them is missing from the configuration.

Command-Line Options
====================

=================================  =====================================================================================
Option                             Meaning
=================================  =====================================================================================
``-t``, ``--timeout``              Run time in seconds (default 60)
``-o``, ``--host-ip``              Destination of the video streams (default: the computer connected over SSH,
                                   otherwise ``10.0.0.2``)
``-u``, ``--udp-port``             Base UDP port (default 5000); ``sinkN`` is sent to this port + 2×N, so ``sink0``
                                   uses 5000 and ``sink1`` uses 5002
``-c``, ``--config-file-path``     Media Library configuration file (default: the ``face_landmarks`` configuration)
``-a``, ``--profile``              Media Library profile to start with
``--use-medialib-service``         Connect to ``media_library_service`` instead of hosting the Media Library
=================================  =====================================================================================

Customization
=============

* **Streams**: ``OVERLAY_STREAMS`` and ``AI_STREAM`` at the top of ``main.cpp`` select which frontend streams get
  the overlay and which one feeds the AI. Add a stream ID to ``OVERLAY_STREAMS`` to draw on another output.
* **What is drawn**: ``set_class_ids_to_draw`` selects the drawn classes (1 person, 2 vehicle, 3 face,
  4 license plate); remove it to draw all of them. ``KEY_LANDMARK_INDICES`` selects which of the 468 face mesh
  points are drawn, and ``set_color_selector`` chooses the box colors. Drawing all 468 points of every face takes
  longer than a frame interval on 4K (about 36 ms per frame with four faces), so the 4K stream then drops frames and
  overlays; keep the drawn set small.
* **Detection**: the tiles, the detector model, the tracker and the detection rate are set in
  ``default_tiling_config()`` in ``../face_landmarks_pipeline_builder.cpp``, which is shared with the
  ``face_landmarks`` application.
* **Flicker versus lag**: ``PERSIST_EXPIRATION_FRAMES`` is how many vision frames the last result can be reused.
  Larger values hide AI frame drops better but keep a face drawn longer after it leaves the scene.
* **Latency**: ``AGGREGATOR_SYNC_TIMEOUT`` is the longest a vision frame waits for its AI result. A frame that waits
  longer is sent on without the overlay.
* **AI load**: landmarks run on every AI frame (``LANDMARKS_EVERY_X_FRAMES``). Running them on every second frame
  halves the landmarks load, but the landmarks then blink at half the AI rate.

Performance
===========

Measured on a Hailo-15H SBC with the 1.13.0 image, IMX678 sensor, default profile, four faces in view:

* ``sink0`` (4K) and ``sink1`` (720p): 30 FPS each, no dropped frames, overlay on every frame.
* Overlay drawing: about 3.7 ms per 4K frame and 1.8 ms per 720p frame.
* Added latency: vision frames wait about 17 ms on average (up to about 40 ms) in the aggregator for their AI result.
* CPU: the application uses about 80% of one core; the system stays about 70% idle.

Limitations
===========

* The encoded streams are delayed by about the AI latency, because each frame waits for its result before it is
  drawn and encoded.
* The overlay is drawn by the CPU, and its cost grows with the number of faces and drawn points. Remove ``sink0``
  from ``OVERLAY_STREAMS`` if the overlay is needed only on the smaller stream.
* The box line thickness is fixed in ``OverlayStage`` and is thin (one pixel) on a 4K frame.
* The AI configuration is taken from the profile at start-up; switching profiles while running is not handled.
* All streams must show the same field of view (same aspect ratio, no digital zoom on one of them), because the
  results are placed with normalized coordinates.
