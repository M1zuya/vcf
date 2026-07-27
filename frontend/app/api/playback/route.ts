import { NextResponse } from "next/server"

// Append-only browser playback telemetry. It is not read by the media
// scheduler and therefore cannot affect the realtime pipeline.
export async function POST(request: Request) {
  try {
    const payload = await request.json()
    console.log("[browser-playback]", JSON.stringify(payload))
    return NextResponse.json({ ok: true })
  } catch {
    return NextResponse.json({ ok: false }, { status: 400 })
  }
}
