import cv2
import numpy as np
import torch
from torchvision import transforms

from opencood.data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor


class ImagePreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(ImagePreprocessor, self).__init__(preprocess_params, train)

 
        self.resize = preprocess_params['args']['resize']
        self.mean = preprocess_params['args']['mean']
        self.std = preprocess_params['args']['std']

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.resize[0], self.resize[1])),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])

    def preprocess(self, img_path):
      
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(img)
        return {'processed_image': img_tensor}

    @staticmethod
    def collate_batch(batch_list):
        image_tensor_list = [item['processed_image'] for item in batch_list]
        image_batch = torch.stack(image_tensor_list, dim=0)
        return {'processed_image': image_batch}