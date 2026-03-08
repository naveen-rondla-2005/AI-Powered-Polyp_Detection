import yaml
import os

# Ne folders correct path lu ikkada ivvu mawa
# Inthaka mundu manam 'cleaned_images' and 'labels' create chesam kada, avi ikkada point cheyali
cwd = os.getcwd() # Present nuvvu unna folder path theeskuntundi

dataset_info = {
    'train': os.path.join(cwd, 'kvasir-seg/cleaned_images'),
    'val': os.path.join(cwd, 'kvasir-seg/cleaned_images'), # Validation ki kuda present idhe vadudham
    'nc': 1,
    'names': ['Polyp']
}

# data.yaml file ga save chesthunnam
with open('data.yaml', 'w') as f:
    yaml.dump(dataset_info, f, default_flow_style=False)

print("Mawa, data.yaml file successfully create ayyindi! 🔥")