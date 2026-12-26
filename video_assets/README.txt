Final Demo Video (115s, 1080p) — Google Drive:
    https://drive.google.com/file/d/13N2DI27AhbytUGOyJUbbpKubPsUSMDTS/view?usp=drivesdk
    (File: spend-it-right-gold.mp4)

---

Drop your voiceover recording into this folder as:

    video_assets/demo_voiceover.mp3

Then re-run from the project root:

    python scripts/render_launch_video.py

The renderer will automatically detect demo_voiceover.mp3, duck the subtle ambient bed underneath it, normalize the mix to ~-14 LUFS (H.264 / AAC / 1920x1080 / BT.709), and overwrite video_assets/spend_it_right_launch_1080p.mp4.
