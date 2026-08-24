# 一、环境配置


## 2、ultralytics

​ 1、安装**【注意 torch 和 torchvision 版本号，2 步可能用】**

```python
pip install ultralytics
```

​ 2、考虑 torch、torchvision 更换【cpu】

```python
pip uninstall torch torchvision
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
