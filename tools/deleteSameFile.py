import os
import glob

def delete_common_pngs(folder1, folder2):
    # 获取文件夹2中的所有PNG文件名
    folder2_files = set(os.path.basename(f) for f in glob.glob(os.path.join(folder2, "*.png")))
    
    # 遍历文件夹1中的PNG文件
    deleted_count = 0
    for file_path in glob.glob(os.path.join(folder1, "*.png")):
        filename = os.path.basename(file_path)
        
        if filename in folder2_files:
            try:
                os.remove(file_path)
                print(f"已删除: {file_path}")
                deleted_count += 1
            except Exception as e:
                print(f"删除失败 '{file_path}': {str(e)}")
    
    print(f"操作完成，共删除 {deleted_count} 个文件")

if __name__ == "__main__":
    folder1 = "D:/Database/Project/YOLO/images_src"
    folder2 = "D:/Database/Project/YOLO/AutoDailyTKFM/datasets/val/images"
    
    # 验证路径有效性
    if not os.path.isdir(folder1):
        print("错误：文件夹1路径无效")
    elif not os.path.isdir(folder2):
        print("错误：文件夹2路径无效")
    else:
        delete_common_pngs(folder1, folder2)