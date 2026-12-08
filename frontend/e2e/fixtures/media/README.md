# Media fixtures for the stubbed video tests

Generated test patterns (no third-party footage, so no license applies beyond this repository's):
ffmpeg's `testsrc2` picture (640x360, 30 fps) with a 440 Hz `sine` tone, 6 seconds, made with ffmpeg 6.1.1.

| File                                                                       | Content                                                                                                                       |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `clip.webm`                                                                | VP9 and Opus; the "original" of the direct-play stub (Playwright's Chromium has no H.264 decoder; WebM plays in every engine) |
| `clip_portrait.webm`                                                       | the same pattern at 360x640 (a portrait phone clip), VP9 and Opus; the original of the portrait stub                          |
| `clip.mp4`                                                                 | H.264 Main and AAC, `faststart`, a keyframe every 3 s                                                                         |
| `hls/index.m3u8`, `hls/init.mp4`, `hls/seg_00000.m4s`, `hls/seg_00001.m4s` | the same H.264 clip as a two-segment fMP4 HLS VOD set, copied from `clip.mp4`                                                 |

Commands:

```bash
SRC="-f lavfi -i testsrc2=size=640x360:rate=30:duration=6 -f lavfi -i sine=frequency=440:sample_rate=48000:duration=6"
ffmpeg $SRC -c:v libvpx-vp9 -b:v 300k -deadline good -cpu-used 4 -c:a libopus -b:a 48k -shortest clip.webm
ffmpeg -f lavfi -i testsrc2=size=360x640:rate=30:duration=6 -f lavfi -i sine=frequency=440:sample_rate=48000:duration=6 \
  -c:v libvpx-vp9 -b:v 200k -deadline good -cpu-used 4 -c:a libopus -b:a 48k -shortest clip_portrait.webm
ffmpeg $SRC -c:v libx264 -profile:v main -pix_fmt yuv420p -b:v 300k -g 90 -keyint_min 90 -sc_threshold 0 \
  -c:a aac -b:a 64k -shortest -movflags +faststart clip.mp4
ffmpeg -i clip.mp4 -c copy -f hls -hls_time 3 -hls_playlist_type vod -hls_segment_type fmp4 \
  -hls_fmp4_init_filename init.mp4 -hls_segment_filename 'hls/seg_%05d.m4s' hls/index.m3u8
```
