"""Comprehensive tests for the AION Vision Engine."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from aion.config.settings import (
    CameraSettings,
    PipelineSettings,
    RuntimeSettings,
    VisionSettings,
)
from aion.core.event_bus import EventBus
from aion.vision import (
    BoundingBox,
    CameraBackend,
    CameraDevice,
    ColorSpace,
    DetectedBody,
    DetectedFace,
    DetectedHand,
    DetectedObject,
    FrameMetadata,
    ProcessedFrame,
    VideoFrame,
    VisionEventNames,
    VisionModule,
    build_vision_module,
)
from aion.vision.camera.manager import CameraManager
from aion.vision.pipeline import FramePipeline, PipelineConfig
from aion.vision.processing import (
    BGRToRGBOperation,
    FrameProcessor,
    GrayscaleOperation,
    NormalizeOperation,
    ResizeOperation,
    RotateOperation,
    TimestampOperation,
)
from aion.vision.providers import (
    MockBodyDetector,
    MockFaceDetector,
    MockFrameProvider,
    MockHandDetector,
    MockObjectDetector,
    NullFaceDetector,
    NullObjectDetector,
)
from aion.vision.tracking import NullFaceTracker, NullObjectTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_frame(
    width: int = 640,
    height: int = 480,
    color_space: ColorSpace = ColorSpace.BGR,
    camera_index: int = 0,
) -> VideoFrame:
    data = bytes([128] * (width * height * 3))
    meta = FrameMetadata(
        width=width,
        height=height,
        color_space=color_space,
        camera_index=camera_index,
    )
    return VideoFrame(data=data, metadata=meta)


# ---------------------------------------------------------------------------
# Configuration Tests
# ---------------------------------------------------------------------------


def test_vision_settings_defaults() -> None:
    """VisionSettings should have sensible defaults out of the box."""
    settings = VisionSettings()
    assert settings.enabled is True
    assert settings.camera.width == 640
    assert settings.camera.height == 480
    assert settings.camera.fps == 30.0
    assert settings.pipeline.buffer_size == 10
    assert settings.pipeline.drop_on_overflow is True
    assert settings.detection.face_confidence_threshold == 0.6


def test_runtime_settings_embeds_vision() -> None:
    """RuntimeSettings must have a vision field with VisionSettings type."""
    rs = RuntimeSettings()
    assert isinstance(rs.vision, VisionSettings)
    assert rs.vision.camera.index == 0


def test_vision_settings_roundtrip(tmp_path) -> None:
    """VisionSettings should survive a JSON save/load cycle."""
    from aion.config.settings import load_settings, save_settings

    custom = RuntimeSettings(
        vision=VisionSettings(
            camera=CameraSettings(index=2, width=1280, height=720, fps=60.0),
            pipeline=PipelineSettings(buffer_size=20, drop_on_overflow=False),
        )
    )
    config_path = tmp_path / "settings.json"
    save_settings(custom, config_path)
    loaded = load_settings(config_path)
    assert loaded.vision.camera.index == 2
    assert loaded.vision.camera.width == 1280
    assert loaded.vision.pipeline.buffer_size == 20
    assert loaded.vision.pipeline.drop_on_overflow is False


# ---------------------------------------------------------------------------
# Domain Model Tests
# ---------------------------------------------------------------------------


def test_bounding_box_computed_properties() -> None:
    bbox = BoundingBox(x=10, y=20, width=100, height=50)
    assert bbox.x2 == 110
    assert bbox.y2 == 70
    assert bbox.area == 5000
    assert bbox.center == (60, 45)


def test_video_frame_properties() -> None:
    frame = make_frame(width=320, height=240)
    assert frame.width == 320
    assert frame.height == 240
    assert frame.color_space == ColorSpace.BGR


def test_processed_frame_has_detections() -> None:
    frame = make_frame()
    pf = ProcessedFrame(
        frame=frame,
        faces=[DetectedFace(confidence=0.9, bounding_box=BoundingBox(0, 0, 50, 50))],
    )
    assert pf.has_detections is True


def test_processed_frame_no_detections() -> None:
    frame = make_frame()
    pf = ProcessedFrame(frame=frame)
    assert pf.has_detections is False


# ---------------------------------------------------------------------------
# Frame Processing Tests
# ---------------------------------------------------------------------------


def test_timestamp_operation_updates_metadata() -> None:
    import time

    frame = make_frame()
    op = TimestampOperation()
    result = op.apply(frame)
    now = time.time()
    ts = result.metadata.timestamp.timestamp()
    assert abs(ts - now) < 2.0


def test_bgr_to_rgb_swaps_channels() -> None:
    # 2 pixels: B=1,G=2,R=3  and  B=4,G=5,R=6
    data = bytes([1, 2, 3, 4, 5, 6])
    meta = FrameMetadata(width=2, height=1, color_space=ColorSpace.BGR)
    frame = VideoFrame(data=data, metadata=meta)
    op = BGRToRGBOperation()
    result = op.apply(frame)
    assert result.data == bytes([3, 2, 1, 6, 5, 4])
    assert result.metadata.color_space == ColorSpace.RGB


def test_bgr_to_rgb_noop_on_rgb_frame() -> None:
    data = bytes([1, 2, 3])
    meta = FrameMetadata(width=1, height=1, color_space=ColorSpace.RGB)
    frame = VideoFrame(data=data, metadata=meta)
    result = BGRToRGBOperation().apply(frame)
    assert result.data == data


def test_grayscale_operation_updates_color_space() -> None:
    frame = make_frame()
    result = GrayscaleOperation().apply(frame)
    assert result.metadata.color_space == ColorSpace.GRAYSCALE


def test_resize_operation_updates_dimensions() -> None:
    frame = make_frame(width=640, height=480)
    result = ResizeOperation(320, 240).apply(frame)
    assert result.metadata.width == 320
    assert result.metadata.height == 240


def test_rotate_90_swaps_dimensions() -> None:
    frame = make_frame(width=640, height=480)
    result = RotateOperation(90).apply(frame)
    assert result.metadata.width == 480
    assert result.metadata.height == 640


def test_rotate_180_preserves_dimensions() -> None:
    frame = make_frame(width=640, height=480)
    result = RotateOperation(180).apply(frame)
    assert result.metadata.width == 640
    assert result.metadata.height == 480


def test_rotate_invalid_angle_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported rotation"):
        RotateOperation(45)


def test_frame_processor_applies_chain() -> None:
    frame = make_frame()
    processor = FrameProcessor(operations=["timestamp", "normalize"])
    result = processor.process(frame)
    assert "timestamp" in result.operations_applied
    assert "normalize" in result.operations_applied


def test_frame_processor_unknown_operation_raises() -> None:
    with pytest.raises(ValueError, match="Unknown operation"):
        FrameProcessor(operations=["nonexistent_op"])


def test_frame_processor_accepts_instance_objects() -> None:
    frame = make_frame()
    processor = FrameProcessor(operations=[TimestampOperation(), NormalizeOperation()])
    result = processor.process(frame)
    assert len(result.operations_applied) == 2


# ---------------------------------------------------------------------------
# Camera Manager Tests
# ---------------------------------------------------------------------------


def test_camera_manager_register_and_list() -> None:
    async def scenario() -> list[CameraDevice]:
        bus = EventBus()
        mgr = CameraManager(event_bus=bus)
        device = CameraDevice(index=0, name="Test Camera", backend=CameraBackend.MOCK)
        await mgr.register_camera(device)
        await bus.shutdown()
        return mgr.list_cameras()

    cameras = asyncio.run(scenario())
    assert len(cameras) == 1
    assert cameras[0].name == "Test Camera"


def test_camera_manager_switch_camera() -> None:
    async def scenario() -> tuple[bool, int]:
        bus = EventBus()
        mgr = CameraManager(event_bus=bus)
        await mgr.register_camera(CameraDevice(index=0, name="Cam0", backend=CameraBackend.MOCK))
        await mgr.register_camera(CameraDevice(index=1, name="Cam1", backend=CameraBackend.MOCK))
        success = await mgr.switch_camera(1)
        await bus.shutdown()
        return success, mgr.active_index

    success, active = asyncio.run(scenario())
    assert success is True
    assert active == 1


def test_camera_manager_switch_to_unknown_fails() -> None:
    async def scenario() -> bool:
        bus = EventBus()
        mgr = CameraManager(event_bus=bus)
        result = await mgr.switch_camera(99)
        await bus.shutdown()
        return result

    assert asyncio.run(scenario()) is False


def test_camera_manager_publishes_connected_event() -> None:
    async def scenario() -> list[str]:
        bus = EventBus()
        observed: list[str] = []

        def capture(event) -> None:
            observed.append(event.name)

        bus.subscribe(capture)
        mgr = CameraManager(event_bus=bus)
        await mgr.register_camera(CameraDevice(index=0, name="TestCam", backend=CameraBackend.MOCK))
        await bus.drain()
        await bus.shutdown()
        return observed

    observed = asyncio.run(scenario())
    assert VisionEventNames.CAMERA_CONNECTED in observed


def test_camera_manager_publishes_disconnected_event() -> None:
    async def scenario() -> list[str]:
        bus = EventBus()
        observed: list[str] = []

        def capture(event) -> None:
            observed.append(event.name)

        bus.subscribe(capture)
        mgr = CameraManager(event_bus=bus)
        await mgr.register_camera(CameraDevice(index=0, name="TestCam", backend=CameraBackend.MOCK))
        await mgr.unregister_camera(0)
        await bus.drain()
        await bus.shutdown()
        return observed

    observed = asyncio.run(scenario())
    assert VisionEventNames.CAMERA_DISCONNECTED in observed


# ---------------------------------------------------------------------------
# Mock Provider Tests
# ---------------------------------------------------------------------------


def test_mock_frame_provider_generates_default_frames() -> None:
    async def scenario() -> int:
        provider = MockFrameProvider(camera_index=0)
        await provider.open(width=640, height=480, fps=30.0)
        count = 0
        frame = await provider.read_frame()
        while frame is not None:
            count += 1
            frame = await provider.read_frame()
        await provider.close()
        return count

    assert asyncio.run(scenario()) == 3


def test_mock_frame_provider_is_open_state() -> None:
    async def scenario() -> tuple[bool, bool]:
        provider = MockFrameProvider()
        before = provider.is_open
        await provider.open(width=640, height=480, fps=30.0)
        during = provider.is_open
        await provider.close()
        return before, during

    before, during = asyncio.run(scenario())
    assert before is False
    assert during is True


def test_mock_object_detector_returns_configured_results() -> None:
    async def scenario() -> list[DetectedObject]:
        frame = make_frame()
        detector = MockObjectDetector(
            results=[DetectedObject(label="person", confidence=0.95, bounding_box=BoundingBox(0, 0, 100, 200))]
        )
        await detector.warmup()
        return await detector.detect(frame)

    results = asyncio.run(scenario())
    assert len(results) == 1
    assert results[0].label == "person"
    assert results[0].confidence == 0.95


def test_null_detectors_return_empty_lists() -> None:
    async def scenario() -> tuple[list, list]:
        frame = make_frame()
        return (
            await NullObjectDetector().detect(frame),
            await NullFaceDetector().detect(frame),
        )

    objects, faces = asyncio.run(scenario())
    assert objects == []
    assert faces == []


# ---------------------------------------------------------------------------
# Pipeline Tests
# ---------------------------------------------------------------------------


def test_pipeline_processes_frames_and_publishes_events() -> None:
    async def scenario() -> tuple[list[str], dict]:
        bus = EventBus()
        observed: list[str] = []

        def capture(event) -> None:
            observed.append(event.name)

        bus.subscribe(capture)

        face = DetectedFace(confidence=0.9, bounding_box=BoundingBox(10, 10, 80, 100), track_id=1)
        obj = DetectedObject(label="cat", confidence=0.85, bounding_box=BoundingBox(0, 0, 50, 50))

        provider = MockFrameProvider(loop=False)
        await provider.open(width=640, height=480, fps=30.0)
        pipeline = FramePipeline(
            provider=provider,
            processor=FrameProcessor(operations=["timestamp"]),
            event_bus=bus,
            config=PipelineConfig(buffer_size=5),
            face_detector=MockFaceDetector(results=[face]),
            object_detector=MockObjectDetector(results=[obj]),
        )
        await pipeline.start(width=640, height=480, fps=30.0)
        await asyncio.sleep(0.3)
        await pipeline.stop()
        await bus.drain()
        await bus.shutdown()
        return observed, pipeline.stats

    observed, stats = asyncio.run(scenario())
    assert VisionEventNames.VISION_STARTED in observed
    assert VisionEventNames.VISION_STOPPED in observed
    assert stats["captured"] > 0


def test_pipeline_single_frame_detection() -> None:
    async def scenario() -> ProcessedFrame:
        bus = EventBus()
        provider = MockFrameProvider(loop=False)
        await provider.open(width=640, height=480, fps=30.0)
        face = DetectedFace(confidence=0.95, bounding_box=BoundingBox(0, 0, 100, 100))
        hand = DetectedHand(confidence=0.88, bounding_box=BoundingBox(0, 0, 60, 60), handedness="right")
        body = DetectedBody(confidence=0.91, bounding_box=BoundingBox(0, 0, 200, 400))

        pipeline = FramePipeline(
            provider=provider,
            processor=FrameProcessor(),
            event_bus=bus,
            face_detector=MockFaceDetector(results=[face]),
            hand_detector=MockHandDetector(results=[hand]),
            body_detector=MockBodyDetector(results=[body]),
        )
        frame = make_frame()
        result = await pipeline.process_single_frame(frame)
        await bus.shutdown()
        return result

    result = asyncio.run(scenario())
    assert len(result.faces) == 1
    assert result.faces[0].confidence == 0.95
    assert len(result.hands) == 1
    assert result.hands[0].handedness == "right"
    assert len(result.bodies) == 1


# ---------------------------------------------------------------------------
# Tracking Tests
# ---------------------------------------------------------------------------


def test_null_object_tracker_passthrough() -> None:
    tracker = NullObjectTracker()
    detections = [DetectedObject(label="car", confidence=0.9, bounding_box=BoundingBox(0, 0, 50, 50))]
    result = tracker.update(detections, uuid4())
    assert result is detections


def test_null_face_tracker_passthrough() -> None:
    tracker = NullFaceTracker()
    faces = [DetectedFace(confidence=0.9, bounding_box=BoundingBox(0, 0, 80, 80))]
    result = tracker.update(faces, uuid4())
    assert result is faces


# ---------------------------------------------------------------------------
# Module Factory Tests
# ---------------------------------------------------------------------------


def test_build_vision_module_returns_module() -> None:
    bus = EventBus()
    module = build_vision_module(event_bus=bus)
    assert isinstance(module, VisionModule)
    assert module.info.name == "vision"


def test_vision_module_lifecycle() -> None:
    bus = EventBus()
    module = build_vision_module(event_bus=bus)
    assert module.status() == "stopped"
    module.start()
    assert module.status() == "running"
    module.stop()
    assert module.status() == "stopped"


def test_build_vision_module_with_custom_settings() -> None:
    bus = EventBus()
    settings = VisionSettings(
        camera=CameraSettings(index=1, width=1280, height=720),
        pipeline=PipelineSettings(buffer_size=20),
    )
    module = build_vision_module(event_bus=bus, settings=settings)
    assert isinstance(module, VisionModule)


# ---------------------------------------------------------------------------
# EventBus Integration Tests
# ---------------------------------------------------------------------------


def test_vision_publishes_face_detected_event() -> None:
    """Brain/Planner can subscribe to face detection events from vision."""

    async def scenario() -> list[dict]:
        bus = EventBus()
        received_payloads: list[dict] = []

        def on_face(event) -> None:
            if event.name == VisionEventNames.FACE_DETECTED:
                received_payloads.append(event.payload)

        bus.subscribe(on_face)

        face = DetectedFace(confidence=0.9, bounding_box=BoundingBox(10, 10, 80, 100), track_id=42)
        provider = MockFrameProvider(loop=False)
        await provider.open(width=640, height=480, fps=30.0)
        pipeline = FramePipeline(
            provider=provider,
            processor=FrameProcessor(operations=["timestamp"]),
            event_bus=bus,
            config=PipelineConfig(buffer_size=5),
            face_detector=MockFaceDetector(results=[face]),
        )
        await pipeline.start(width=640, height=480, fps=30.0)
        await asyncio.sleep(0.3)
        await pipeline.stop()
        await bus.drain()
        await bus.shutdown()
        return received_payloads

    payloads = asyncio.run(scenario())
    assert len(payloads) > 0
    assert payloads[0]["count"] == 1
    assert payloads[0]["faces"][0]["track_id"] == 42


def test_vision_publishes_object_detected_event() -> None:
    async def scenario() -> list[str]:
        bus = EventBus()
        observed: list[str] = []

        def capture(event) -> None:
            observed.append(event.name)

        bus.subscribe(capture)
        obj = DetectedObject(label="laptop", confidence=0.97, bounding_box=BoundingBox(0, 0, 100, 60))
        provider = MockFrameProvider(loop=False)
        await provider.open(width=640, height=480, fps=30.0)
        pipeline = FramePipeline(
            provider=provider,
            processor=FrameProcessor(),
            event_bus=bus,
            object_detector=MockObjectDetector(results=[obj]),
        )
        await pipeline.start()
        await asyncio.sleep(0.3)
        await pipeline.stop()
        await bus.drain()
        await bus.shutdown()
        return observed

    observed = asyncio.run(scenario())
    assert VisionEventNames.OBJECT_DETECTED in observed
