import tkinter as tk

def update_color(_=None):
    # 获取滑块的值
    r = r_slider.get()
    g = g_slider.get()
    b = b_slider.get()
    
    # 将RGB值转换为十六进制颜色代码
    color = f"#{r:02x}{g:02x}{b:02x}"
    
    # 更新窗口背景颜色
    root.config(bg=color)
    status_label.config(text=f"当前颜色: {color}", bg=color, fg="white" if (r * 0.299 + g * 0.587 + b * 0.114) > 186 else "black")

# 创建主窗口
root = tk.Tk()
root.title("RGB颜色展示")
root.geometry("300x300")

# 滑块和标签
tk.Label(root, text="R (0-255):").pack(anchor='w', padx=10)
r_slider = tk.Scale(root, from_=0, to=255, orient=tk.HORIZONTAL, length=200, command=update_color)
r_slider.set(0)  # 设置初始值
r_slider.pack(padx=10)

tk.Label(root, text="G (0-255):").pack(anchor='w', padx=10)
g_slider = tk.Scale(root, from_=0, to=255, orient=tk.HORIZONTAL, length=200, command=update_color)
g_slider.set(0)  # 设置初始值
g_slider.pack(padx=10)

tk.Label(root, text="B (0-255):").pack(anchor='w', padx=10)
b_slider = tk.Scale(root, from_=0, to=255, orient=tk.HORIZONTAL, length=200, command=update_color)
b_slider.set(0)  # 设置初始值
b_slider.pack(padx=10)

# 状态标签
status_label = tk.Label(root, text="当前颜色: #000000", pady=10)
status_label.pack()

# 初始化窗口背景颜色
root.config(bg="#000000")

# 运行主循环
root.mainloop()