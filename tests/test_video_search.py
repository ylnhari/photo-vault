import math

import pytest


def test_search_timestamps_cover_full_video_beyond_eight_frames(monkeypatch):
    import video

    monkeypatch.setattr(video, "probe", lambda _path: {"duration_s": 12.0})
    monkeypatch.setattr(video, "_scene_timestamps", lambda *_args, **_kwargs: [])

    stamps = video.search_timestamps("synthetic-video", fps=2.0)

    assert len(stamps) == 24
    assert stamps[0] == 0.25
    assert stamps[-1] == 11.75
    assert all(0 <= stamp < 12 for stamp in stamps)


def test_search_timestamps_include_detected_cuts_with_post_cut_offset(monkeypatch):
    import video

    monkeypatch.setattr(video, "probe", lambda _path: {"duration_s": 5.0})
    monkeypatch.setattr(video, "_scene_timestamps", lambda *_args, **_kwargs: [0.7, 3.25])

    stamps = video.search_timestamps("synthetic-video", fps=1.0)

    assert 0.75 in stamps
    assert 3.3 in stamps
    assert all(0 <= stamp < 5 for stamp in stamps)


@pytest.mark.parametrize("duration", [None, 0, -1, math.nan, math.inf])
def test_search_timestamps_reject_invalid_durations(monkeypatch, duration):
    import video

    monkeypatch.setattr(video, "probe", lambda _path: {"duration_s": duration})
    with pytest.raises(ValueError, match="duration"):
        video.search_timestamps("synthetic-video", fps=2.0)


@pytest.mark.parametrize("fps", [0, -1, 31, math.nan, math.inf])
def test_search_timestamps_reject_invalid_rates(monkeypatch, fps):
    import video

    with pytest.raises(ValueError, match="sampling rate"):
        video.search_timestamps("synthetic-video", fps=fps)


def test_tiny_video_cut_timestamp_stays_inside_duration(monkeypatch):
    import video

    monkeypatch.setattr(video, "probe", lambda _path: {"duration_s": 0.0004})
    monkeypatch.setattr(video, "_scene_timestamps", lambda *_args, **_kwargs: [0.0])

    stamps = video.search_timestamps("synthetic-video", fps=2.0)

    assert stamps
    assert all(0 <= stamp < 0.0004 for stamp in stamps)


def test_search_frame_fails_closed_when_decoder_returns_no_frame(monkeypatch):
    import video

    monkeypatch.setattr(video, "_extract_at_timestamps", lambda *_args, **_kwargs: [])
    with pytest.raises(ValueError, match="could not be decoded"):
        video.search_frame("synthetic-video", 0.5)


def test_search_frame_returns_synthetic_decoded_frame(monkeypatch):
    import video

    frame = b"synthetic-frame-bytes"
    monkeypatch.setattr(video, "_extract_at_timestamps", lambda _path, stamps: [frame] if stamps == [0.5] else [])

    assert video.search_frame("synthetic-video", 0.5) == frame
