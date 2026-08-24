
import os
import cv2
import numpy as np
from onnxruntime.quantization import quantize_dynamic, QuantType, quantize_static,CalibrationDataReader
from onnxruntime.quantization.preprocess import quant_pre_process
class MyDataReader(CalibrationDataReader):
    def __init__(self, images_folder, input_name):
        self.input_name = input_name
        # 加载并预处理一些图片数据 (例如 100 张)
        # 这里的预处理必须和模型推理时完全一致（缩放、归一化等）
        self.data = [] # 填充预处理后的 numpy 数组
         # 挑选 100 张左右裁剪好的文字条
        image_files = [os.path.join(images_folder, f) for f in os.listdir(images_folder) if f.endswith(('.jpg', '.png'))][:100]
        
        for path in image_files:
            img = cv2.imread(path)
            if img is None: continue
            
            # --- 模拟 PaddleOCR 的预处理 ---
            # 1. Resize (以常用的 48x320 为例，请根据你模型的实际输入修改)
            h, w = 48, 320
            img = cv2.resize(img, (w, h))
            
            # 2. 归一化 (如果是经典 PaddleOCR 预处理)
            img = img.astype(np.float32)
            img = img / 255.0
            img = (img - 0.5) / 0.5 # 模拟 mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
            
            # 3. HWC -> CHW 并增加 Batch 维度
            img = img.transpose(2, 0, 1) # (3, 48, 320)
            img = np.expand_dims(img, axis=0) # (1, 3, 48, 320)
            
            self.data.append(img)
        self.enum_data = None
    def get_next(self):
        if self.enum_data is None:
            self.enum_data = iter([{self.input_name: d} for d in self.data])
        return next(self.enum_data, None)


if __name__ == '__main__':
    model_yolo = 'D:\\Database\\Project\\YOLO\\train_res_model\\tkfm_25062201_10_100_v11s_640_31\\best.onnx'
    model_yolo_int8 = 'D:\\Database\\Project\\YOLO\\train_res_model\\tkfm_25062201_10_100_v11s_640_31\\best_int8.onnx'

    yolo_pre = model_yolo.replace('.onnx', '_preprocess.onnx')
    quant_pre_process(model_yolo  , yolo_pre)

    model_crnn = 'D:\\Database\\Project\\PP-OCRv5_mobile_rec_infer\\inference.onnx'
    model_crnn_int8 = 'D:\\Database\\Project\\PP-OCRv5_mobile_rec_infer\\inference_int8.onnx'

    crnn_pre =  model_crnn.replace('.onnx', '_preprocess.onnx')

    #print("正在为 CRNN 执行预处理...")
    #quant_pre_process(model_crnn  , crnn_pre, skip_symbolic_shape_inference = True)
    quant_pre_process(model_crnn  , crnn_pre, skip_symbolic_shape = True)
    # 获取输入节点名称 (通常是 'x')
    # session = ort.InferenceSession(crnn_pre)
    # input_name = session.get_inputs()[0].name
    # print(f"检测到输入节点名为: {input_name}")

    # quantize_dynamic(yolo_pre, 
    #              model_yolo_int8, 
    #              weight_type=QuantType.QInt8,   # 建议用 QInt8
    #              per_channel=True,             # 卷积模型必备
    #              reduce_range=False)            # 现代 CPU 设为 False
    print("量化yolo模型完成")
    quantize_dynamic(crnn_pre, 
                    model_crnn_int8, 
                    weight_type=QuantType.QInt8,   # 建议用 QInt8
                    per_channel=True,             # 卷积模型必备
                    reduce_range=False)            # 现代 CPU 设为 False
    # dr = MyDataReader("./calibration_images", "input_node_name")
    # quantize_static(
    #     crnn_pre, 
    #     model_crnn_int8, 
    #     calibration_data_reader=dr,  # 必须传入
    #     quant_format=QuantFormat.QDQ,
    #     calibrate_method=CalibrationMethod.Entropy,
    #     weight_type=QuantType.QInt8
    # )paddle2onnx --model_dir ./inference_model \