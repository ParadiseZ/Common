import torch
from pytorchocr.base_ocr_v20 import BaseOCRV20
import yaml
import os

# PaddleOCR -->  pt --> ncnn 转换步骤
# 一、PaddleOCR --> pytorch
# PaddleOCR2Pytorch项目完成。
# 二、pth --> pt(torchscript)，基于PaddleOCR2Pytorch项目完成。
# 1. Load the model configuration from a YAML file.
# 2. Load the model weights from a .pth file.
# 3. Modify the model configuration to set the correct number of output channels based on the character dictionary.
# 4. Initialize the model with the modified configuration.
# 5. Load the model weights into the initialized model.
# 6. Create a dummy input tensor with the specified dimensions (1, 3, 48, 320).
# 7. Use torch.jit.trace to trace the model with the dummy input.
# 8. Save the traced model to a .pt file.
# 9. Handle any exceptions that occur during the process and print appropriate error messages.
# 10. Print the absolute path of the saved .pt file.
# 三、pt --> ncnn
# pnnx ch_ptocr_v4_rec_infer.pt inputshape=[1,3,48,320] inputshape2=[1,3,48,480]

# Function to load configuration from YAML file
def load_config_from_yaml(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def main():
    # Define paths relative to the script or project root
    # Assuming the script is run from the project root d:\Database\Project\PaddleOCR2Pytorch
    project_root = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(project_root, 'configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml')
    weights_path = os.path.join(project_root, 'ch_ptocr_v4_rec_infer.pth')
    output_pt_path = os.path.join(project_root, "ch_ptocr_v4_rec_infer.pt")

    # Load configuration from YAML
    # Check if config file exists
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {os.path.abspath(config_path)}")
        return
    full_config = load_config_from_yaml(config_path)

    # Extract character_dict_path and use_space_char from Global config
    global_config = full_config.get('Global', {})
    character_dict_path_rel = global_config.get('character_dict_path', 'ppocr/utils/ppocr_keys_v1.txt') # Default if not found
    use_space_char = global_config.get('use_space_char', True)

    # Construct absolute path for character_dict_path
    # Assuming character_dict_path is relative to the project root or a standard location within pytorchocr
    # For this example, let's assume it's relative to the project root if not absolute
    if not os.path.isabs(character_dict_path_rel):
        # Try to construct path relative to where common dicts might be, or project root
        # This part might need adjustment based on actual dict file location in PaddleOCR structure
        # A common pattern is 'ppocr/utils/char_dict.txt'
        # For PP-OCRv4, it's often 'ppocr/utils/ppocr_keys_v1.txt'
        # Let's assume it's relative to the project root for now if not found in a 'ppocr/utils' style path
        potential_dict_path = os.path.join(project_root, character_dict_path_rel)
        if not os.path.exists(potential_dict_path):
            # Fallback or error if dict path is crucial and not found
            # Try another common location if specific to this model series
            # Example: 'pytorchocr/utils/dict/chinese_cht_dict.txt' for some models
            # For ch_PP-OCRv4_rec.yml, the dict is 'ppocr/utils/ppocr_keys_v1.txt'
            # We need to ensure this path is correct relative to where the script expects it or where it's stored.
            # The config itself might store it like './ppocr/utils/ppocr_keys_v1.txt'
            # Let's assume the path in YAML is relative to the config file's directory or project root.
            # If config_path is './configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml'
            # and character_dict_path is 'ppocr/utils/ppocr_keys_v1.txt'
            # then the path could be project_root + 'ppocr/utils/ppocr_keys_v1.txt'
            character_dict_path = os.path.join(os.path.dirname(config_path), '..', '..', '..', character_dict_path_rel) # Adjust based on actual structure
            character_dict_path = os.path.normpath(character_dict_path)
            if not os.path.exists(character_dict_path):
                 # Try direct relative path from project root as specified in default
                character_dict_path = os.path.join(project_root, character_dict_path_rel)
                if not os.path.exists(character_dict_path):
                    print(f"Error: Character dictionary file not found at {character_dict_path} or {potential_dict_path}")
                    return
        else:
            character_dict_path = potential_dict_path
    else:
        character_dict_path = character_dict_path_rel

    if not os.path.exists(character_dict_path):
        print(f"Error: Character dictionary file not found at {os.path.abspath(character_dict_path)}")
        return

    # Read character dictionary and calculate out_channels
    with open(character_dict_path, 'r', encoding='utf-8') as f:
        characters = [line.strip() for line in f]
    num_characters = len(characters)
    
    # out_channels = num_characters + 1 (for blank) + (1 if use_space_char else 0)
    # For CTC head, it's num_classes (chars + space if used) + 1 (blank)
    # If use_space_char is true, space is already in the dict or handled by the model structure
    # The 'out_channels' in config usually means num_classes + 1 (blank)
    # Let's verify how ppocr_keys_v1.txt handles space. It includes space.
    out_channels = num_characters + 2 # +1 for blank token, +1 to match checkpoint expectation
    # If use_space_char is true and space is NOT in dict, then it would be num_characters + 1 (space) + 1 (blank)
    # But ppocr_keys_v1.txt includes space, so num_characters already accounts for it if use_space_char is true.

    # Get Architecture config
    arch_config = full_config['Architecture']
    # Update out_channels_list in Head config
    if 'Head' in arch_config and isinstance(arch_config['Head'], dict):
        # The head class (e.g., MultiHead, or specific heads like CTCHead) expects out_channels_list
        arch_config['Head']['out_channels_list'] = {'CTCLabelDecode': out_channels}
        # model_type is already part of arch_config as arch_config is full_config['Architecture']
    else:
        print("Error: 'Head' configuration is missing or not a dictionary in Architecture.")
        return

    # Initialize the model using the modified Architecture configuration
    model = BaseOCRV20(arch_config)
    
    # Check if weights file exists
    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found at {os.path.abspath(weights_path)}")
        return
    # Load the pre-trained weights
    state_dict = torch.load(weights_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.net.eval()

    # Create a dummy input with the specified dimensions (1, 3, 48, 320)
    dummy_input = torch.randn(1, 3, 48, 320)
    
    # Trace the model
    try:
        traced_script_module = torch.jit.trace(model.net, dummy_input)
    except Exception as e:
        print(f"Error during model tracing: {e}")
        print("Please ensure the model architecture defined in the YAML matches the weights and is compatible with TorchScript tracing.")
        return
    
    # Save the traced model
    try:
        traced_script_module.save(output_pt_path)
        print(f"转换完成，已保存为 {os.path.abspath(output_pt_path)}")
    except Exception as e:
        print(f"Error saving traced model: {e}")

if __name__ == '__main__':
    main()