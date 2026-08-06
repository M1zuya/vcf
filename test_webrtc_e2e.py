import asyncio

import requests
from aiortc import RTCPeerConnection, RTCSessionDescription


async def main():
    pc = RTCPeerConnection()
    tracks = {}

    @pc.on("track")
    def on_track(track):
        tracks[track.kind] = track

    pc.addTransceiver("audio", direction="recvonly")
    pc.addTransceiver("video", direction="recvonly")
    await pc.setLocalDescription(await pc.createOffer())
    response = await asyncio.to_thread(
        requests.post,
        "http://127.0.0.1:14002/webrtc/offer/e2e-test?character_id=su_shi",
        json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
        timeout=20,
    )
    response.raise_for_status()
    answer = response.json()
    await pc.setRemoteDescription(
        RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
    )

    async def wait_connected():
        while pc.connectionState not in {"connected", "failed", "closed"}:
            await asyncio.sleep(0.05)
        assert pc.connectionState == "connected", pc.connectionState

    await asyncio.wait_for(wait_connected(), timeout=10)
    while not {"audio", "video"}.issubset(tracks):
        await asyncio.sleep(0.02)
    audio = await asyncio.wait_for(tracks["audio"].recv(), timeout=10)
    video = await asyncio.wait_for(tracks["video"].recv(), timeout=20)
    print(
        f"webrtc e2e passed state={pc.connectionState} "
        f"audio={audio.sample_rate}Hz/{audio.samples} "
        f"video={video.width}x{video.height} pts={video.pts}"
    )
    await pc.close()


if __name__ == "__main__":
    asyncio.run(main())
