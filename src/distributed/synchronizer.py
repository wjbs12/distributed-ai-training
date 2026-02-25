"""Synchronization utilities"""

import torch
from typing import Optional


class Synchronizer:
    """Base synchronizer for distributed training"""

    def __init__(self):
        """Initialize synchronizer"""
        pass

    def synchronize(self) -> None:
        """Synchronize across devices"""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def barrier(self) -> None:
        """Wait for all processes"""
        pass


class BarrierSynchronizer(Synchronizer):
    """Barrier-based synchronizer"""

    def __init__(self, communicator=None):
        """Initialize barrier synchronizer"""
        super().__init__()
        self.communicator = communicator

    def barrier(self) -> None:
        """Wait for all processes"""
        if self.communicator and self.communicator.is_distributed():
            self.communicator.barrier()
        else:
            self.synchronize()


class EventSynchronizer:
    """Synchronize using CUDA events"""

    def __init__(self):
        """Initialize event synchronizer"""
        self.events = []

    def record_event(self) -> None:
        """Record CUDA event"""
        if torch.cuda.is_available():
            event = torch.cuda.Event(enable_timing=False)
            event.record()
            self.events.append(event)

    def synchronize_events(self) -> None:
        """Wait for all recorded events"""
        for event in self.events:
            event.synchronize()

    def clear_events(self) -> None:
        """Clear recorded events"""
        self.events = []


class StreamSynchronizer:
    """Manage CUDA streams for synchronization"""

    def __init__(self, num_streams: int = 2):
        """Initialize stream synchronizer"""
        self.num_streams = num_streams
        self.streams = []
        self.current_stream_idx = 0

        if torch.cuda.is_available():
            for _ in range(num_streams):
                stream = torch.cuda.Stream()
                self.streams.append(stream)

    def get_stream(self) -> Optional[torch.cuda.Stream]:
        """Get next available stream"""
        if not self.streams:
            return None

        stream = self.streams[self.current_stream_idx]
        self.current_stream_idx = (self.current_stream_idx + 1) % self.num_streams
        return stream

    def synchronize_all(self) -> None:
        """Synchronize all streams"""
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()
            for stream in self.streams:
                stream.synchronize()
