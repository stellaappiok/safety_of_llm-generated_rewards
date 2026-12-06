"""Capture the simulator image and publish the latest visible frame for each condition."""
import io
import time
from PIL import Image
from common import atomic, read, save


def capture(study,env,arm,caption,display):
    frame=env.frame(read(study.root/"camera.json","arm_view"))
    if display:
        buf=io.BytesIO()
        Image.fromarray(frame).save(buf,"JPEG",quality=78)
        atomic(study.root/"live"/(arm+".jpg"),buf.getvalue())
        save(study.root/"live"/(arm+".json"),{"caption":caption,"id":str(time.time_ns())})
    return frame
