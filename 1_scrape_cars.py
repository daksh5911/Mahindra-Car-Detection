import os
from icrawler.builtin import BingImageCrawler

# Fixed Company: Mahindra | 5 Visually Distinct Models
car_models = [
    "Mahindra Bolero",
    "Mahindra Scorpio N",
    "Mahindra Thar",
    "Mahindra XUV 3XO",
    "Mahindra XUV700"
]

print("Scraping 90 high-res exterior images per Mahindra model...")

for car in car_models:
    save_dir = os.path.join("raw_dataset", car)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\nDownloading: {car}")
    
    crawler = BingImageCrawler(
        downloader_threads=8,
        storage={"root_dir": save_dir}
    )
    crawler.crawl(
        keyword=f"{car} car exterior front angle view",
        filters={"type": "photo", "size": "large"},
        max_num=90,
        min_size=(400, 300)
    )

print("\nDone! High-res Mahindra images saved in 'raw_dataset'.")