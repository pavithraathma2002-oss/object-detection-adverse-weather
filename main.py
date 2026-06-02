from Image_preprocessing import *
import argparse
import os


def denoising_of_image(folder_path, directory_path, denoiser):
    """Process all images in folder_path and save results to directory_path."""
    file_names = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]

    if not file_names:
        print(f"No images found in {folder_path}")
        return

    os.makedirs(directory_path, exist_ok=True)

    for filename in file_names:
        img = cv2.imread(os.path.join(folder_path, filename))
        if img is None:
            print(f"Skipping {filename} — could not read image.")
            continue

        if denoiser == "Rain":
            img_derained = ImageDerained()
            final_image = img_derained.derainer(img)
            final_image = cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB)

        elif denoiser == "Fog":
            img_dehazed = ImageDehazer()
            haze_corrected = img_dehazed.dehazer(img)
            final_image = img_dehazed.increase_brightness(haze_corrected, value=60)
            final_image = cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB)

        else:
            print(f"Unknown denoiser type: {denoiser}. Use 'Rain' or 'Fog'.")
            return

        cv2.imwrite(os.path.join(directory_path, filename), final_image)

    print(f"[{denoiser}] Processed {len(file_names)} images → {directory_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Adverse Weather Image Preprocessing Pipeline — dehazing and deraining."
    )
    parser.add_argument("--fog-input", type=str, default="data/DAWN/Fog",
                        help="Path to folder containing foggy images")
    parser.add_argument("--fog-output", type=str, default="processed/dehazed",
                        help="Path to save dehazed images")
    parser.add_argument("--rain-input", type=str, default="data/DAWN/Rain",
                        help="Path to folder containing rainy images")
    parser.add_argument("--rain-output", type=str, default="processed/derained",
                        help="Path to save derained images")
    parser.add_argument("--skip-fog", action="store_true",
                        help="Skip fog processing")
    parser.add_argument("--skip-rain", action="store_true",
                        help="Skip rain processing")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.skip_fog:
        print(f"Starting dehazing: {args.fog_input}")
        denoising_of_image(args.fog_input, args.fog_output, "Fog")
        dehazed = [f for f in os.listdir(args.fog_output) if os.path.isfile(os.path.join(args.fog_output, f))]
        print(f"Dehazed images saved: {len(dehazed)}")

    if not args.skip_rain:
        print(f"Starting deraining: {args.rain_input}")
        denoising_of_image(args.rain_input, args.rain_output, "Rain")
        derained = [f for f in os.listdir(args.rain_output) if os.path.isfile(os.path.join(args.rain_output, f))]
        print(f"Derained images saved: {len(derained)}")


if __name__ == "__main__":
    main()
