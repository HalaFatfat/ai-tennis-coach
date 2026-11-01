
# THETIS RGB Dataset Downloader
# Person A - Data Preparation

from pathlib import Path
import time
import requests

from config import THETIS_RAW


# 1. GitHub API for THETIS RGB videos
API = "https://api.github.com/repos/THETIS-dataset/dataset/contents/VIDEO_RGB"

# 2. Dataset destination from shared project configuration
DEST = Path(THETIS_RAW) / "VIDEO_RGB"


# 3. Create an HTTP session
session = requests.Session()
session.headers.update({
    "User-Agent": "AI-Tennis-Coach-Downloader"
})


# 4. Read GitHub API information
def get_json(url):
    response = session.get(url, timeout=60)
    response.raise_for_status()
    return response.json()


# 5. Download one video safely
def download_video(file, destination):
    expected_size = file["size"]

    # Skip videos already downloaded successfully
    if (
        destination.exists()
        and destination.stat().st_size == expected_size
    ):
        print(f"Already downloaded: {destination.name}")
        return True

    # Save incomplete downloads separately
    temp = destination.with_name(destination.name + ".part")

    for attempt in range(1, 4):
        try:
            with session.get(
                file["download_url"],
                stream=True,
                timeout=(30, 120)
            ) as response:
                response.raise_for_status()

                with open(temp, "wb") as output:
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        if chunk:
                            output.write(chunk)

            # Verify the downloaded file size
            if temp.stat().st_size != expected_size:
                raise ValueError("Incomplete file size")

            # Replace only after successful download
            temp.replace(destination)

            print(f"Downloaded: {destination.name}")
            return True

        except (
            requests.RequestException,
            OSError,
            ValueError
        ) as error:
            print(f"Attempt {attempt}/3 failed: {error}")

            if attempt < 3:
                time.sleep(5)

    return False


# 6. Download all RGB folders
def main():
    DEST.mkdir(parents=True, exist_ok=True)

    print(f"Dataset destination: {DEST}")

    folders = get_json(API)
    folders = [
        f for f in folders
        if f["type"] == "dir"
    ]

    total = 0
    failed = []

    for folder in folders:
        name = folder["name"]

        output_folder = DEST / name
        output_folder.mkdir(exist_ok=True)

        files = get_json(folder["url"])

        videos = [
            f for f in files
            if f["name"].lower().endswith(".avi")
        ]

        print(f"\nProcessing {name}: {len(videos)} videos")

        for file in videos:
            destination = output_folder / file["name"]

            if download_video(file, destination):
                total += 1
            else:
                failed.append(f"{name}/{file['name']}")

    print("\n========== DOWNLOAD SUMMARY ==========")
    print(f"Available videos: {total}")
    print(f"Failed downloads: {len(failed)}")

    for filename in failed:
        print("FAILED:", filename)


if __name__ == "__main__":
    main()
