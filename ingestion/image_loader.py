# ingestion/image_loader.py

from PIL import Image


class ImageLoader:

    @staticmethod
    def load_image(image_path):

        image = Image.open(image_path)

        return image