"""Record frames from one training worker and publish the closed AVI."""
from common import HZ, atomic

try:
    import cv2
except ImportError:
    cv2 = None


FRAME_STRIDE = 4


class TrainingVideo:
    def __init__(self, run, condition, budget, size):
        self.run = run
        self.condition = condition
        self.budget = budget
        self.frames = 0
        self.writer = None
        self.pending = run / f".training_{condition}.recording.avi"
        if cv2 is None:
            self.warn("OpenCV is unavailable.")
            return
        width, height = size
        try:
            self.writer = cv2.VideoWriter(str(self.pending), cv2.VideoWriter_fourcc(*"MJPG"),
                                          HZ / FRAME_STRIDE, (width, height + 26))
            if not self.writer.isOpened():
                self.warn("The MJPEG encoder could not open the video.")
        except (cv2.error, OSError) as exc:
            self.warn(str(exc))

    def warn(self, message):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.pending.unlink(missing_ok=True)
        atomic(self.run / f"training_{self.condition}_video_note.txt",
               f"Training video {self.condition} could not be saved. {message}")

    def write(self, rgb, step):
        if self.writer is None:
            return
        try:
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            frame = cv2.copyMakeBorder(frame, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            label = f"{self.condition}   Training   Step {step:,} / {self.budget:,}"
            cv2.putText(frame, label, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 245, 240), 1)
            self.writer.write(frame)
            self.frames += 1
        except (cv2.error, OSError) as exc:
            self.warn(str(exc))

    def close(self):
        if self.writer is None:
            return
        try:
            self.writer.release()
            self.writer = None
            if not self.frames:
                self.pending.unlink(missing_ok=True)
                return
            video = cv2.VideoCapture(str(self.pending))
            try:
                if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != self.frames or not video.read()[0]:
                    raise OSError("The saved frames could not be verified.")
            finally:
                video.release()
            suffix = "" if self.frames * FRAME_STRIDE == self.budget else "_partial"
            self.pending.replace(self.run / f"training_{self.condition}{suffix}.avi")
        except (cv2.error, OSError) as exc:
            self.warn(str(exc))
