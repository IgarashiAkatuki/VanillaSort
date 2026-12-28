"""Read bounded SpikeInterface blocks and preserve physical voltage calibration."""

from __future__ import annotations

import numpy as np


class TraceSource:
    """One segment. Only the signal reader knows about SpikeInterface storage."""

    def __init__(self, recording):
        if recording.get_num_segments() != 1:
            raise ValueError("sort_recording requires one segment. Use sort() for multiple segments.")
        self.recording = recording
        self.fs = float(recording.get_sampling_frequency())
        self.channels = recording.get_num_channels()
        self.samples = recording.get_num_samples()
        self.locations = np.asarray(recording.get_channel_locations(), dtype=np.float64)
        if self.locations.shape != (self.channels, 2) or not np.isfinite(self.locations).all():
            raise ValueError("Expected finite 2D electrode locations in micrometres")
        if self.channels < 4:
            raise ValueError("The full engine requires at least four physical channels")

        self.gain = 1.0
        self.scaled = False
        if recording.has_scaleable_traces():
            gains = np.asarray(recording.get_channel_gains())
            offsets = np.asarray(recording.get_channel_offsets())
            if not np.all(np.isfinite(gains)) or not np.all(np.isfinite(offsets)):
                raise ValueError("Channel gains and offsets must be finite")
            if np.all(gains == gains[0]) and not offsets.any():
                # Match the raw binary benchmark. Scale once, after transferring to the device.
                self.gain = float(gains[0])
            else:
                self.scaled = True

    def read(self, start: int, stop: int) -> np.ndarray:
        raw = self.recording.get_traces(segment_index=0, start_frame=start, end_frame=stop, return_in_uV=self.scaled)
        return np.asarray(raw)
