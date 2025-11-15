import cv2
from pathlib import Path
from shared_variables import DATASET_FOLDER

camera = cv2.VideoCapture(0)


def make_dataset(dataset_folder: str, label: str) -> None:
    # Create the label directory if it doesn't exist
    label_dir = Path(dataset_folder) / label
    label_dir.mkdir(parents=True, exist_ok=True)
    
    # Find the next available image number
    existing_images = list(label_dir.glob("*.jpg"))
    start_index = len(existing_images)
    
    image_count = start_index

    print("Press 's' to save current frame, 'q' to finish capturing")

    while True:
        returned_value, frame = camera.read()
        if not returned_value:
            break

        cv2.imshow(f"Frame {label} - Press 's' to save, 'q' to quit",
                   frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            # Save the current frame
            image_path = label_dir / f"{image_count}.jpg"
            cv2.imwrite(str(image_path), frame)
            print(f"Saved image {image_count}.jpg")
            image_count += 1
        elif key == ord('q'):
            break

    print(f"Saved {image_count - start_index} images for {label}")


def main():
    while True:
        prompt = ("What class do you want to make the dataset for? "
                  "(Cat, Dog, etc.), press 'q' to exit: ")
        label = input(prompt)
        if label == 'q':
            break
        make_dataset(DATASET_FOLDER, label)
        print(f"Dataset for {label} created successfully")
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
