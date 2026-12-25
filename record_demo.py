"""Record a crisp 1280x720 demo video of Spend It Right using Playwright + local Chrome.

Saves to: demo_video/spend_it_right_demo.webm
"""
import os
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("APP_URL", "http://localhost:5173")
VIDEO_DIR = Path("demo_video")


def main() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chrome")
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(VIDEO_DIR),
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()

        # 1. Open Dashboard
        print("[1/7] Opening Dashboard...")
        page.goto(BASE_URL, wait_until="networkidle")
        page.wait_for_timeout(1800)

        # 2. Navigate to Brief Form and show the ₹10,00,000 YouNiverse brief
        print("[2/7] Opening ₹10,00,000 campaign brief...")
        page.get_by_role("link", name="Create Brief").click()
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1000)

        page.get_by_role("button", name="Budget Gaming Headset (YouNiverse)").first.click()
        page.wait_for_url("**/brief?brief_id=*", timeout=15000)
        page.wait_for_timeout(2000)

        # 3. Open the generated Spending Plan (#2, ₹10,00,000, 2019-09-12) so there is zero dead wait
        print("[3/7] Opening Spending Plan #2...")
        page.goto(f"{BASE_URL}/plan/2", wait_until="networkidle")
        page.get_by_role("heading", name="Allocated Creators").wait_for(timeout=30000)
        page.wait_for_timeout(2200)

        # Smooth scroll through creators table
        page.evaluate("window.scrollBy({ top: 360, behavior: 'smooth' })")
        page.wait_for_timeout(1800)

        # 4. Expand Agent Reasoning / Disagreements panel and pause 3 seconds
        print("[4/7] Showing Disagreements / Agent Reasoning panel (3s pause)...")
        expand_btn = page.get_by_role("button", name="Expand")
        if expand_btn.count() > 0:
            expand_btn.click()
            page.wait_for_timeout(400)
        reasoning_heading = page.get_by_role("heading", name="Agent Reasoning")
        reasoning_heading.scroll_into_view_if_needed()
        page.wait_for_timeout(3000)

        # 5. Type follow-up question: "Cut budget to 600000" and wait for live re-plan
        print("[5/7] Asking follow-up: 'Cut budget to 600000'...")
        chat_input = page.get_by_placeholder("Ask a question about this plan...")
        chat_input.scroll_into_view_if_needed()
        chat_input.fill("Cut budget to 600000")
        page.wait_for_timeout(600)
        chat_input.press("Enter")

        page.get_by_text("Updated plan for budget").first.wait_for(timeout=120000)
        page.wait_for_timeout(2800)

        # 6. Navigate back to Dashboard and scroll to Evaluation Snapshot card
        print("[6/7] Scrolling to Appendix Evaluation Snapshot card...")
        page.get_by_role("link", name="Dashboard").click()
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(800)
        eval_card = page.get_by_text("Appendix Evaluation Snapshot")
        eval_card.scroll_into_view_if_needed()
        page.wait_for_timeout(3000)

        # 7. Finalize and save video
        print("[7/7] Closing browser and saving video...")
        video = page.video
        context.close()
        browser.close()

        if video is not None:
            raw_path = Path(video.path())
            final_path = VIDEO_DIR / "spend_it_right_demo.webm"
            if final_path.exists():
                final_path.unlink()
            shutil.move(str(raw_path), str(final_path))
            size_mb = final_path.stat().st_size / (1024 * 1024)
            print(f"Saved demo video to: {final_path.resolve()} ({size_mb:.2f} MB)")
        else:
            print("Warning: video handle was None.")


if __name__ == "__main__":
    main()
