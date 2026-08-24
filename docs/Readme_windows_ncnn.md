# 说明

* **文中所有的版本是建立在本次成功进行的前提下，如果不成功，则需要对应情况对应处理**

* **所有编译、运行都在Release上，如果要在Debug上，视情况修改（如编译命令Release改为Debug、存在文件小数点前一位是d的文件则改为此文件）**

# 一、环境配置【cmake:cmake-3.30.0-rc2-windows-x86_64】

* cmake安装**【[3.30.0-rc2](https://github.com/Kitware/CMake/releases/download/v3.30.0-rc2/cmake-3.30.0-rc2-windows-x86_64.zip)、[3.16.5](https://github.com/Kitware/CMake/releases/download/v3.16.5/cmake-3.16.5-win64-x64.zip)】**新旧版本都需要，或者尝试更新的版本，和小于3.16.5的版本、环境变量配置；
* [Microsoft Visual Studio2022](https://visualstudio.microsoft.com/zh-hans/thank-you-downloading-visual-studio/?sku=Community&channel=Release&version=VS2022&source=VSLandingPage&cid=2030&passive=false)先只安装，后面有安装、配置步骤
* **注意：**以下未特指时，cmake版本都是使用的**3.30.0-rc2**新版。先只配置3.30.0-rc2的环境变量
* 所有编译都在**Microsoft Visual Studio**的**X64 Native Tools Command Prompt for VS2022**窗口

## 1、opencv

* 安装：官网下载windows版本【[opencv-4.10.0-windows](https://github.com/opencv/opencv/releases/download/4.10.0/opencv-4.10.0-windows.exe)】后解压到目录

* 环境变量配置：系统环境变量下添加bin和lib目录

  ```js
  D:\Database\SDK\opencv-4.10.0\opencv\build\x64\vc16\bin
  D:\Database\SDK\opencv-4.10.0\opencv\build\x64\vc16\lib
  ```

## 2、protobuf

**①安装：**下载后解压到目录【[protobuf-27.3](https://github.com/protocolbuffers/protobuf/releases/download/v27.3/protobuf-27.3.zip)】，后面编译步骤注意更改命令中的文件夹名称

**②安装abseil-cpp：**下载【[abseil-cpp-20240722.0.tar.gz](https://github.com/abseil/abseil-cpp/releases/download/20240722.0/abseil-cpp-20240722.0.tar.gz)】后解压到**protobuf-27.3/third_party/abseil-cpp**

**③安装zlib：**下载后解压到随意目录【[zlib1.3.1](https://www.zlib.net/zlib131.zip)】

**④编译zlib：**在zlib文件夹下执行下面的命令：

```c++
>mkdir build_vs2022
>cd build_vs2022
>cmake -G"NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=%cd%/install ../
>nmake
>nmake install
```

**⑤复制zlib：**（若不复制，后面需要更改编译命令中zlib相应路径）将第④步中install文件夹下的内容，复制到**protobuf-27.3/third_party/zlib**中。

**⑥编译protobuf：**到protobuf-27.3文件夹下执行：

```c++
>mkdir build_vs2022
>cd build_vs2022
>cmake -G"NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=%cd%/install -Dprotobuf_BUILD_TESTS=OFF -Dprotobuf_MSVC_STATIC_RUNTIME=OFF -DZLIB_LIBRARY=../third_party/zlib/lib/zlib.lib -DZLIB_INCLUDE_DIR=../third_party/zlib/include -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_STANDARD_REQUIRED=ON -DCMAKE_CXX_FLAGS="/std:c++20" -DCMAKE_CXX_FLAGS="/EHsc" ../
>nmake
>nmake install
```

* 其中的**-DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_FLAGS="/std:c++20"**和Microsoft Visual Studio版本有关
* nmake命令时间较长

## 3、ncnn

* **将cmake的3.30.0-rc2版本环境变量路径，更改为3.16.5的**
* 重启**X64 Native Tools Command Prompt for VS2022**窗口
* 安装：官网下载【[ncnn-20240410-full-source](https://github.com/Tencent/ncnn/releases/download/20240102/ncnn-20240102-windows-vs2022.zip)】版本
* 编译：**【注意protobuf的目录】**

```c++
>mkdir build_vs2022
>cd build_vs2022
>cmake -G"NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=%cd%/install -DProtobuf_INCLUDE_DIR=D:\Database\SDK\protobuf-27.3\build_vs2022\install\include -DProtobuf_LIBRARIES=D:\Database\SDK\protobuf-27.3\build_vs2022\install\lib\libprotobuf.lib -DProtobuf_PROTOC_EXECUTABLE=D:\Database\SDK\protobuf-27.3\build_vs2022\install\bin\protoc.exe -DNCNN_VULKAN=OFF -DNCNN_GNU_INLINE_ASM=OFF -DNCNN_BENCHMARK=OFF ../
>nmake
```

```c++
>nmake install
```

## 4、Microsoft Visual Studio

* 安装：选择包含cmake的那部分安装，路径看情况自己选择
* 创建项目：包含Hello World的c++项目

* 视图→其他窗口→属性管理器→Release|x64，添加新项目属性，此处命名（Release_X64）【如果之前有创建，可以添加现有属性表】，添加属性

### **①、包含目录设置**

* 右键上面的Release_X64→属性，通用属性→VC++目录→包含目录，添加以下目录

```c++
D:\Database\SDK\protobuf-27.3\build_vs2022\install\include\google\protobuf
D:\Database\SDK\protobuf-27.3\build_vs2022\install\include
D:\Database\SDK\ncnn-20240410-full-source\build_vs2022\install\include\ncnn
D:\Database\SDK\ncnn-20240410-full-source\build_vs2022\install\include
D:\Database\SDK\opencv-4.10.0\opencv\build\include\opencv2
D:\Database\SDK\opencv-4.10.0\opencv\build\include
```

### **②、库目录设置**

* 通用属性→VC++目录→库目录

```js
D:\Database\SDK\protobuf-27.3\build_vs2022\install\lib
D:\Database\SDK\ncnn-20240410-full-source\build_vs2022\install\lib
D:\Database\SDK\opencv-4.10.0\opencv\build\x64\vc16\lib
```

### **③、附加依赖项设置**

* 通用属性→链接器→输入→附加依赖项

```c++
ncnn.lib
opencv_world4100.lib
libprotobuf.lib
```

### **④、预处理器定义设置**

* 通用属性→c/c++→预处理器→预处理器定义

```c++
NOMINMAX
_CRT_SECURE_NO_DEPRECATE
_SCL_SECURE_NO_DEPRECATE
```

### **⑤、运行库设置**

* 通用属性→C/C++→代码生成→运行库
* 选择**"多线程DLL(/MD)"**

决定了应用程序使用哪种类型的Microsoft C运行时（CRT）库。以下是这些选项的详细解释：

1. **MD** (Multi-threaded Dynamic Link Library):
   * 表示使用多线程的动态链接库版本的运行时库。
   * 应用程序将链接到运行时库的DLL（msvcrt.dll），这意味着运行时库的代码是动态加载的。
   * 适用于发布版本的应用程序，因为它允许多个应用程序共享同一个CRT DLL。
2. **MDd** (Multi-threaded Debug Dynamic Link Library):
   * 类似于MD，但用于调试版本的应用程序。
   * 它同样链接到运行时库的DLL，但使用了调试版本的CRT DLL（msvcrtd.dll），提供了额外的调试信息和内存检查功能。
   * 适用于调试版本的应用程序。
3. **MT** (Multi-threaded Static Link Library):
   * 表示使用多线程的静态链接库版本的运行时库。
   * 应用程序将直接链接到运行时库的静态库文件，而不是DLL。
   * 适用于那些不允许外部DLL依赖的应用程序，或者需要减少启动时间的应用程序。
   * 适用于发布版本的应用程序。
4. **MTd** (Multi-threaded Debug Static Link Library):
   * 类似于MT，但用于调试版本的应用程序。
   * 它直接链接到调试版本的静态库文件（libcpmtd.lib），提供了额外的调试信息和内存检查功能。
   * 适用于调试版本的应用程序。

**⑥、确定：点击确定后，再次右键**Release_X64，点击保存。

# 二、推理

## 1、在（解决方案管理器），源文件中新增yolo.cpp【参照yolov8.cpp】

```c++
#include <yolo.h>

#include "cpu.h"

#include <memory>
#include <vector>
#include <algorithm>
#include "layer.h"
#include "net.h"


#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <float.h>
#include <stdio.h>

constexpr auto MAX_STRIDE = 32;

static inline float intersection_area(const Object& a, const Object& b)
{
    cv::Rect_<float> inter = a.rect & b.rect;
    return inter.area();
}

static void qsort_descent_inplace(std::vector<Object>& objects, int left, int right)
{
    int i = left;
    int j = right;
    float p = objects[(left + right) / 2].prob;

    while (i <= j)
    {
        while (objects[i].prob > p)
            i++;

        while (objects[j].prob < p)
            j--;

        if (i <= j)
        {
            // swap
            std::swap(objects[i], objects[j]);

            i++;
            j--;
        }
    }

#pragma omp parallel sections
    {
#pragma omp section
        {
            if (left < j) qsort_descent_inplace(objects, left, j);
        }
#pragma omp section
        {
            if (i < right) qsort_descent_inplace(objects, i, right);
        }
    }
}

static void qsort_descent_inplace(std::vector<Object>& objects)
{
    if (objects.empty())
        return;

    qsort_descent_inplace(objects, 0, objects.size() - 1);
}

static void nms_sorted_bboxes(const std::vector<Object>& faceobjects, std::vector<int>& picked, float nms_threshold, bool agnostic = false)
{
    picked.clear();

    const int n = faceobjects.size();

    std::vector<float> areas(n);
    for (int i = 0; i < n; i++)
    {
        areas[i] = faceobjects[i].rect.area();
    }

    for (int i = 0; i < n; i++)
    {
        const Object& a = faceobjects[i];

        int keep = 1;
        for (int j = 0; j < (int)picked.size(); j++)
        {
            const Object& b = faceobjects[picked[j]];

            if (!agnostic && a.label != b.label)
                continue;

            // intersection over union
            float inter_area = intersection_area(a, b);
            float union_area = areas[i] + areas[picked[j]] - inter_area;
            // float IoU = inter_area / union_area
            if (inter_area / union_area > nms_threshold)
                keep = 0;
        }

        if (keep)
            picked.push_back(i);
    }
}

static inline float sigmoid(float x)
{
    return static_cast<float>(1.f / (1.f + exp(-x)));
}

static inline float clampf(float d, float min, float max)
{
    const float t = d < min ? min : d;
    return t > max ? max : t;
}

static void parse_yolov8_detections(
    float* inputs, float confidence_threshold,
    int num_channels, int num_anchors, int num_labels,
    int infer_img_width, int infer_img_height,
    std::vector<Object>& objects)
{
    std::vector<Object> detections;
    cv::Mat output = cv::Mat((int)num_channels, (int)num_anchors, CV_32F, inputs).t();

    for (int i = 0; i < num_anchors; i++)
    {
        const float* row_ptr = output.row(i).ptr<float>();
        const float* bboxes_ptr = row_ptr;
        const float* scores_ptr = row_ptr + 4;
        const float* max_s_ptr = std::max_element(scores_ptr, scores_ptr + num_labels);
        float score = *max_s_ptr;
        if (score > confidence_threshold)
        {
            float x = *bboxes_ptr++;
            float y = *bboxes_ptr++;
            float w = *bboxes_ptr++;
            float h = *bboxes_ptr;

            float x0 = clampf((x - 0.5f * w), 0.f, (float)infer_img_width);
            float y0 = clampf((y - 0.5f * h), 0.f, (float)infer_img_height);
            float x1 = clampf((x + 0.5f * w), 0.f, (float)infer_img_width);
            float y1 = clampf((y + 0.5f * h), 0.f, (float)infer_img_height);

            cv::Rect_<float> bbox;
            bbox.x = x0;
            bbox.y = y0;
            bbox.width = x1 - x0;
            bbox.height = y1 - y0;
            Object object;
            object.label = max_s_ptr - scores_ptr;
            object.prob = score;
            object.rect = bbox;
            detections.push_back(object);
        }
    }
    objects = detections;
}

static void cv_show(const char* title, cv::Mat& img, const int waitTime)
{
    cv::imshow(title, img);
    cv::waitKey(waitTime);
    cv::destroyAllWindows();
}
static void pretty_print(const ncnn::Mat& m, const int w)

{
    int c = m.c;
    int d = m.d;
    int h = m.h;
    //int w = m.w;
    for (int q = 0; q < c; q++)
    {
        const float* ptr = m.channel(q);
        for (int z = 0; z < d; z++)
        {
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    printf("%f ", ptr[x]);
                }
                ptr += m.w;
                printf("\n");
            }
            printf("\n");
        }
        printf("------------------------\n");
    }
}

static void visualize(const char* title, const ncnn::Mat& m)
{
    std::vector<cv::Mat> normed_feats(m.c);

    for (int i = 0; i < m.c; i++)
    {
        cv::Mat tmp(m.h, m.w, CV_32FC1, (void*)(const float*)m.channel(i));

        cv::normalize(tmp, normed_feats[i], 0, 255, cv::NORM_MINMAX, CV_8U);

        cv::cvtColor(normed_feats[i], normed_feats[i], cv::COLOR_GRAY2BGR);
        //cv::cvtColor(normed_feats[i], normed_feats[i], cv::COLOR_RGB2BGR);

        // check NaN
        for (int y = 0; y < m.h; y++)
        {
            const float* tp = tmp.ptr<float>(y);
            uchar* sp = normed_feats[i].ptr<uchar>(y);
            for (int x = 0; x < m.w; x++)
            {
                float v = tp[x];
                if (v != v)
                {
                    sp[0] = 0;
                    sp[1] = 0;
                    sp[2] = 255;
                }

                sp += 3;
            }
        }
    }

    int tw = m.w < 10 ? 32 : m.w < 20 ? 16 : m.w < 40 ? 8 : m.w < 80 ? 4 : m.w < 160 ? 2 : 1;
    int th = (m.c - 1) / tw + 1;

    cv::Mat show_map(m.h * th, m.w * tw, CV_8UC3);
    show_map = cv::Scalar(127);

    // tile
    for (int i = 0; i < m.c; i++)
    {
        int ty = i / tw;
        int tx = i % tw;

        normed_feats[i].copyTo(show_map(cv::Rect(tx * m.w, ty * m.h, m.w, m.h)));
    }

    cv::resize(show_map, show_map, cv::Size(0, 0), 2, 2, cv::INTER_NEAREST);
    cv_show(title, show_map);
}
Yolo::Yolo()
{
    blob_pool_allocator.set_size_compare_ratio(0.f);
    workspace_pool_allocator.set_size_compare_ratio(0.f);
    target_size = 640;
    norm_vals[0] = 1 / 255.f;
    norm_vals[1] = 1 / 255.f;
    norm_vals[2] = 1 / 255.f;
    mean_vals[0] = 0;
    mean_vals[1] = 0;
    mean_vals[2] = 0;
}
int Yolo::load(const char* modeltype, int _target_size, const float* _mean_vals, const float* _norm_vals, bool use_gpu)
{
    yolo.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(ncnn::get_big_cpu_count());

    yolo.opt = ncnn::Option();
#if NCNN_VULKAN
    yolo.opt.use_vulkan_compute = use_gpu;
#endif
    yolo.opt.num_threads = ncnn::get_big_cpu_count();
    yolo.opt.blob_allocator = &blob_pool_allocator;
    yolo.opt.workspace_allocator = &workspace_pool_allocator;
    char parampath[100];
    char modelpath[100];
    sprintf(parampath, "%s.param", modeltype);
    sprintf(modelpath, "%s.bin", modeltype);
    yolo.load_param(parampath);
    yolo.load_model(modelpath);
    target_size = _target_size;
    norm_vals[0] = _norm_vals[0];
    norm_vals[1] = _norm_vals[1];
    norm_vals[2] = _norm_vals[2];
    mean_vals[0] = _mean_vals[0];
    mean_vals[1] = _mean_vals[1];
    mean_vals[2] = _mean_vals[2];
    return 0;
}

int Yolo::detect(const cv::Mat& bgr, std::vector<Object>& objects, const int num_labels, float prob_threshold, float nms_threshold)
{
    int img_w = bgr.cols;
    int img_h = bgr.rows;

    // letterbox pad to multiple of MAX_STRIDE
    int w = img_w;
    int h = img_h;
    float scale = 1.f;
    if (w > h)
    {
        scale = (float)target_size / w;
        w = target_size;
        h = h * scale;
    }
    else
    {
        scale = (float)target_size / h;
        h = target_size;
        w = w * scale;
    }

    ncnn::Mat in = ncnn::Mat::from_pixels_resize(bgr.data, ncnn::Mat::PIXEL_BGR2RGB, img_w, img_h, w, h);

    int wpad = (target_size + MAX_STRIDE - 1) / MAX_STRIDE * MAX_STRIDE - w;
    int hpad = (target_size + MAX_STRIDE - 1) / MAX_STRIDE * MAX_STRIDE - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 114.f);

    //const float norm_vals[3] = { 1 / 255.f, 1 / 255.f, 1 / 255.f };
    in_pad.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = yolo.create_extractor();

    ex.input("in0", in_pad);

    std::vector<Object> proposals;

    // stride 32
    {
        ncnn::Mat out;
        ex.extract("out0", out);

        std::vector<Object> objects32;
        //const int num_labels = 80; // COCO has detect 80 object labels.
        parse_yolov8_detections(
            (float*)out.data, prob_threshold,
            out.h, out.w, num_labels,
            in_pad.w, in_pad.h,
            objects32);
        proposals.insert(proposals.end(), objects32.begin(), objects32.end());
    }

    // sort all proposals by score from highest to lowest
    qsort_descent_inplace(proposals);

    // apply nms with nms_threshold
    std::vector<int> picked;
    nms_sorted_bboxes(proposals, picked, nms_threshold);

    int count = picked.size();

    objects.resize(count);
    for (int i = 0; i < count; i++)
    {
        objects[i] = proposals[picked[i]];

        // adjust offset to original unpadded
        float x0 = (objects[i].rect.x - (wpad / 2)) / scale;
        float y0 = (objects[i].rect.y - (hpad / 2)) / scale;
        float x1 = (objects[i].rect.x + objects[i].rect.width - (wpad / 2)) / scale;
        float y1 = (objects[i].rect.y + objects[i].rect.height - (hpad / 2)) / scale;

        // clip
        x0 = std::max(std::min(x0, (float)(img_w - 1)), 0.f);
        y0 = std::max(std::min(y0, (float)(img_h - 1)), 0.f);
        x1 = std::max(std::min(x1, (float)(img_w - 1)), 0.f);
        y1 = std::max(std::min(y1, (float)(img_h - 1)), 0.f);

        objects[i].rect.x = x0;
        objects[i].rect.y = y0;
        objects[i].rect.width = x1 - x0;
        objects[i].rect.height = y1 - y0;
    }
    return 0;
}

int Yolo::draw(cv::Mat& bgr, const std::vector<Object>& objects)
{
    static const unsigned char colors[19][3] = {
        {54, 67, 244},
        {99, 30, 233},
        {176, 39, 156},
        {183, 58, 103},
        {181, 81, 63},
        {243, 150, 33},
        {244, 169, 3},
        {212, 188, 0},
        {136, 150, 0},
        {80, 175, 76},
        {74, 195, 139},
        {57, 220, 205},
        {59, 235, 255},
        {7, 193, 255},
        {0, 152, 255},
        {34, 87, 255},
        {72, 85, 121},
        {158, 158, 158},
        {139, 125, 96}
    };
    int color_index = 0;

    cv::Mat image = bgr.clone();

    for (size_t i = 0; i < objects.size(); i++)
    {
        const Object& obj = objects[i];

        const unsigned char* color = colors[color_index % 19];
        color_index++;

        cv::Scalar cc(color[0], color[1], color[2]);

        fprintf(stderr, "%d = %.5f at %.2f %.2f %.2f x %.2f\n", obj.label, obj.prob,
            obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height);

        cv::rectangle(image, obj.rect, cc, 2);

        char text[256];
        //sprintf(text, "%s %.1f%%", obj.label, obj.prob * 100);
        sprintf(text, "idx:%d %.1f%%", obj.label, obj.prob * 100);

        int baseLine = 0;
        cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);

        int x = obj.rect.x;
        int y = obj.rect.y - label_size.height - baseLine;
        if (y < 0)
            y = 0;
        if (x + label_size.width > image.cols)
            x = image.cols - label_size.width;

        cv::rectangle(image, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
            cc, -1);

        cv::putText(image, text, cv::Point(x, y + label_size.height),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255));
    }
    cv_show("result", image);
    return 0;
}
```

## 2、在头文件中新增yolo.h

```c++
#pragma once
#ifndef YOLO_H
#define YOLO_H

#include <opencv2/core/core.hpp>
#include <net.h>
struct Object
{
    cv::Rect_<float> rect;
    int label;
    float prob;
};


void cv_show(const char* title, cv::Mat& img, const int waitTime = 3000);
class Yolo
{
public:
    Yolo();
    int load(const char* modeltype, int _target_size, const float* _mean_vals, const float* _norm_vals, bool use_gpu = false);

    int detect(const cv::Mat& rgb, std::vector<Object>& objects, const int num_classes, float prob_threshold = 0.25f, float nms_threshold = 0.45f);

    int draw(cv::Mat& bgr, const std::vector<Object>& objects);


private:
    ncnn::Net yolo;
    int target_size;
    float mean_vals[3];
    float norm_vals[3];
    ncnn::UnlockedPoolAllocator blob_pool_allocator;
    ncnn::PoolAllocator workspace_pool_allocator;
};
#endif // NANODET_H
```

## 3、在创建的项目源文件中添加【main】

```c++
#include <iostream>

#include "yolo.h"

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
using namespace cv;
int mymain()
{
    const char* modeltypes[] =
    {
        //reinterpret_cast<const char *>(modelPath),
        "D:/Database/Project/YOLO/AutoDailyTKFM/model/best_ncnn_model/model.ncnn"
    };

    const int target_sizes[] =
    {
            640,
    };

    const float mean_vals[][3] =
    {
            {103.53f, 116.28f, 123.675f},
    };

    const float norm_vals[][3] =
    {
            { 1 / 255.f, 1 / 255.f, 1 / 255.f },
    };
    //std::cout << "Hello World!\n";
    static Yolo* g_yolo = new Yolo;
    cv::Mat image = imread("D:/Database/Project/YOLO/AutoDailyTKFM/datasets/images/test/0055.png");
    g_yolo ->load(modeltypes[0], 640, mean_vals[0], norm_vals[0],FALSE);
    std::vector<Object> objects;
    cv::Mat copyImage = image.clone();
    g_yolo->detect(copyImage, objects,3);
    cv::Mat drawImg = copyImage.clone();
    g_yolo->draw(drawImg, objects);
    namedWindow("predict");
    imshow("predict", drawImg);
    waitKey(5000);
    destroyAllWindows();
}
int ew =mymain();
```

## 4、参考说明

```c++
#include <yolo.h>

#include "cpu.h"

#include <memory>
#include <vector>
#include <algorithm>
#include "layer.h"
#include "net.h"


#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <float.h>
#include <stdio.h>

constexpr auto MAX_STRIDE = 32;

static inline float intersection_area(const Object& a, const Object& b)
{
    cv::Rect_<float> inter = a.rect & b.rect;
    return inter.area();
}

static void qsort_descent_inplace(std::vector<Object>& objects, int left, int right)
{
    int i = left;
    int j = right;
    float p = objects[(left + right) / 2].prob;

    while (i <= j)
    {
        while (objects[i].prob > p)
            i++;

        while (objects[j].prob < p)
            j--;

        if (i <= j)
        {
            // swap
            std::swap(objects[i], objects[j]);

            i++;
            j--;
        }
    }

#pragma omp parallel sections
    {
#pragma omp section
        {
            if (left < j) qsort_descent_inplace(objects, left, j);
        }
#pragma omp section
        {
            if (i < right) qsort_descent_inplace(objects, i, right);
        }
    }
}

static void qsort_descent_inplace(std::vector<Object>& objects)
{
    if (objects.empty())
        return;

    qsort_descent_inplace(objects, 0, objects.size() - 1);
}

static void nms_sorted_bboxes(const std::vector<Object>& faceobjects, std::vector<int>& picked, float nms_threshold, bool agnostic = false)
{
    picked.clear();

    const int n = faceobjects.size();

    std::vector<float> areas(n);
    for (int i = 0; i < n; i++)
    {
        areas[i] = faceobjects[i].rect.area();
    }

    for (int i = 0; i < n; i++)
    {
        const Object& a = faceobjects[i];

        int keep = 1;
        for (int j = 0; j < (int)picked.size(); j++)
        {
            const Object& b = faceobjects[picked[j]];

            if (!agnostic && a.label != b.label)
                continue;

            // intersection over union
            float inter_area = intersection_area(a, b);
            float union_area = areas[i] + areas[picked[j]] - inter_area;
            // float IoU = inter_area / union_area
            if (inter_area / union_area > nms_threshold)
                keep = 0;
        }

        if (keep)
            picked.push_back(i);
    }
}

static inline float sigmoid(float x)
{
    return static_cast<float>(1.f / (1.f + exp(-x)));
}

static inline float clampf(float d, float min, float max)
{
    const float t = d < min ? min : d;
    return t > max ? max : t;
}

static void parse_yolov8_detections(
    float* inputs, float confidence_threshold,
    int num_channels, int num_anchors, int num_labels,
    int infer_img_width, int infer_img_height,
    std::vector<Object>& objects)
{
    std::vector<Object> detections;
    cv::Mat output = cv::Mat((int)num_channels, (int)num_anchors, CV_32F, inputs).t();

    for (int i = 0; i < num_anchors; i++)
    {
        const float* row_ptr = output.row(i).ptr<float>();
        const float* bboxes_ptr = row_ptr;
        const float* scores_ptr = row_ptr + 4;
        const float* max_s_ptr = std::max_element(scores_ptr, scores_ptr + num_labels);
        float score = *max_s_ptr;
        if (score > confidence_threshold)
        {
            float x = *bboxes_ptr++;
            float y = *bboxes_ptr++;
            float w = *bboxes_ptr++;
            float h = *bboxes_ptr;

            float x0 = clampf((x - 0.5f * w), 0.f, (float)infer_img_width);
            float y0 = clampf((y - 0.5f * h), 0.f, (float)infer_img_height);
            float x1 = clampf((x + 0.5f * w), 0.f, (float)infer_img_width);
            float y1 = clampf((y + 0.5f * h), 0.f, (float)infer_img_height);

            cv::Rect_<float> bbox;
            bbox.x = x0;
            bbox.y = y0;
            bbox.width = x1 - x0;
            bbox.height = y1 - y0;
            Object object;
            object.label = max_s_ptr - scores_ptr;
            object.prob = score;
            object.rect = bbox;
            detections.push_back(object);
        }
    }
    objects = detections;
}

static void cv_show(const char* title,cv::Mat & img, const int waitTime)
{
    cv::imshow(title, img);
    cv::waitKey(waitTime);
    cv::destroyAllWindows();
}
static void pretty_print(const ncnn::Mat& m, const int w)

{
    int c = m.c;
    int d = m.d;
    int h = m.h;
    //int w = m.w;
    for (int q = 0; q < c; q++)
    {
        const float* ptr = m.channel(q);
        for (int z = 0; z < d; z++)
        {
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    printf("%f ", ptr[x]);
                }
                ptr += m.w;
                printf("\n");
            }
            printf("\n");
        }
        printf("------------------------\n");
    }
}

static void visualize(const char* title, const ncnn::Mat& m)
{
    std::vector<cv::Mat> normed_feats(m.c);

    for (int i = 0; i < m.c; i++)
    {
        cv::Mat tmp(m.h, m.w, CV_32FC1, (void*)(const float*)m.channel(i));

        cv::normalize(tmp, normed_feats[i], 0, 255, cv::NORM_MINMAX, CV_8U);

        cv::cvtColor(normed_feats[i], normed_feats[i], cv::COLOR_GRAY2BGR);
        //cv::cvtColor(normed_feats[i], normed_feats[i], cv::COLOR_RGB2BGR);

        // check NaN
        for (int y = 0; y < m.h; y++)
        {
            const float* tp = tmp.ptr<float>(y);
            uchar* sp = normed_feats[i].ptr<uchar>(y);
            for (int x = 0; x < m.w; x++)
            {
                float v = tp[x];
                if (v != v)
                {
                    sp[0] = 0;
                    sp[1] = 0;
                    sp[2] = 255;
                }

                sp += 3;
            }
        }
    }

    int tw = m.w < 10 ? 32 : m.w < 20 ? 16 : m.w < 40 ? 8 : m.w < 80 ? 4 : m.w < 160 ? 2 : 1;
    int th = (m.c - 1) / tw + 1;

    cv::Mat show_map(m.h * th, m.w * tw, CV_8UC3);
    show_map = cv::Scalar(127);

    // tile
    for (int i = 0; i < m.c; i++)
    {
        int ty = i / tw;
        int tx = i % tw;

        normed_feats[i].copyTo(show_map(cv::Rect(tx * m.w, ty * m.h, m.w, m.h)));
    }

    cv::resize(show_map, show_map, cv::Size(0, 0), 2, 2, cv::INTER_NEAREST);
    cv_show(title, show_map);
}
Yolo::Yolo()
{
	blob_pool_allocator.set_size_compare_ratio(0.f);
	workspace_pool_allocator.set_size_compare_ratio(0.f);
	target_size = 640;
	norm_vals[0] = 1 / 255.f;
	norm_vals[1] = 1 / 255.f;
	norm_vals[2] = 1 / 255.f;
    mean_vals[0] = 0;
    mean_vals[1] = 0;
    mean_vals[2] = 0;
}
int Yolo::load(const char* modeltype, int _target_size,const float* _mean_vals, const float* _norm_vals, bool use_gpu)
{
	yolo.clear();
	ncnn::set_cpu_powersave(2);
	ncnn::set_omp_num_threads(ncnn::get_big_cpu_count());

	yolo.opt = ncnn::Option();
#if NCNN_VULKAN
	yolo.opt.use_vulkan_compute = use_gpu;
#endif
	yolo.opt.num_threads = ncnn::get_big_cpu_count();
	yolo.opt.blob_allocator = &blob_pool_allocator;
	yolo.opt.workspace_allocator = &workspace_pool_allocator;
	char parampath[100];
	char modelpath[100];
	sprintf(parampath, "%s.param", modeltype);
	sprintf(modelpath, "%s.bin", modeltype);
	yolo.load_param(parampath);
	yolo.load_model(modelpath);
	target_size = _target_size;
	norm_vals[0] = _norm_vals[0];
	norm_vals[1] = _norm_vals[1];
	norm_vals[2] = _norm_vals[2];
    mean_vals[0] = _mean_vals[0];
    mean_vals[1] = _mean_vals[1];
    mean_vals[2] = _mean_vals[2];
	return 0;
}

int Yolo::detect(const cv::Mat& bgr, std::vector<Object>& objects, const int num_labels, float prob_threshold, float nms_threshold)
{
    int img_w = bgr.cols;
    int img_h = bgr.rows;

    // letterbox pad to multiple of MAX_STRIDE
    int w = img_w;
    int h = img_h;
    float scale = 1.f;
    if (w > h)
    {
        scale = (float)target_size / w;
        w = target_size;
        h = h * scale;
    }
    else
    {
        scale = (float)target_size / h;
        h = target_size;
        w = w * scale;
    }

    ncnn::Mat in = ncnn::Mat::from_pixels_resize(bgr.data, ncnn::Mat::PIXEL_BGR2RGB, img_w, img_h, w, h);

    int wpad = (target_size + MAX_STRIDE - 1) / MAX_STRIDE * MAX_STRIDE - w;
    int hpad = (target_size + MAX_STRIDE - 1) / MAX_STRIDE * MAX_STRIDE - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 114.f);

    //const float norm_vals[3] = { 1 / 255.f, 1 / 255.f, 1 / 255.f };
    in_pad.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = yolo.create_extractor();

    ex.input("in0", in_pad);

    std::vector<Object> proposals;

    // stride 32
    {
        ncnn::Mat out;
        ex.extract("out0", out);

        std::vector<Object> objects32;
        //const int num_labels = 80; // COCO has detect 80 object labels.
        parse_yolov8_detections(
            (float*)out.data, prob_threshold,
            out.h, out.w, num_labels,
            in_pad.w, in_pad.h,
            objects32);
        proposals.insert(proposals.end(), objects32.begin(), objects32.end());
    }

    // sort all proposals by score from highest to lowest
    qsort_descent_inplace(proposals);

    // apply nms with nms_threshold
    std::vector<int> picked;
    nms_sorted_bboxes(proposals, picked, nms_threshold);

    int count = picked.size();

    objects.resize(count);
    for (int i = 0; i < count; i++)
    {
        objects[i] = proposals[picked[i]];

        // adjust offset to original unpadded
        float x0 = (objects[i].rect.x - (wpad / 2)) / scale;
        float y0 = (objects[i].rect.y - (hpad / 2)) / scale;
        float x1 = (objects[i].rect.x + objects[i].rect.width - (wpad / 2)) / scale;
        float y1 = (objects[i].rect.y + objects[i].rect.height - (hpad / 2)) / scale;

        // clip
        x0 = std::max(std::min(x0, (float)(img_w - 1)), 0.f);
        y0 = std::max(std::min(y0, (float)(img_h - 1)), 0.f);
        x1 = std::max(std::min(x1, (float)(img_w - 1)), 0.f);
        y1 = std::max(std::min(y1, (float)(img_h - 1)), 0.f);

        objects[i].rect.x = x0;
        objects[i].rect.y = y0;
        objects[i].rect.width = x1 - x0;
        objects[i].rect.height = y1 - y0;
    }
	return 0;
}

int Yolo::draw(cv::Mat& bgr, const std::vector<Object>& objects)
{
    static const unsigned char colors[19][3] = {
        {54, 67, 244},
        {99, 30, 233},
        {176, 39, 156},
        {183, 58, 103},
        {181, 81, 63},
        {243, 150, 33},
        {244, 169, 3},
        {212, 188, 0},
        {136, 150, 0},
        {80, 175, 76},
        {74, 195, 139},
        {57, 220, 205},
        {59, 235, 255},
        {7, 193, 255},
        {0, 152, 255},
        {34, 87, 255},
        {72, 85, 121},
        {158, 158, 158},
        {139, 125, 96}
    };
    int color_index = 0;

    cv::Mat image = bgr.clone();

    for (size_t i = 0; i < objects.size(); i++)
    {
        const Object& obj = objects[i];

        const unsigned char* color = colors[color_index % 19];
        color_index++;

        cv::Scalar cc(color[0], color[1], color[2]);

        fprintf(stderr, "%d = %.5f at %.2f %.2f %.2f x %.2f\n", obj.label, obj.prob,
            obj.rect.x, obj.rect.y, obj.rect.width, obj.rect.height);

        cv::rectangle(image, obj.rect, cc, 2);

        char text[256];
        //sprintf(text, "%s %.1f%%", obj.label, obj.prob * 100);
        sprintf(text, "idx:%d %.1f%%", obj.label, obj.prob * 100);

        int baseLine = 0;
        cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);

        int x = obj.rect.x;
        int y = obj.rect.y - label_size.height - baseLine;
        if (y < 0)
            y = 0;
        if (x + label_size.width > image.cols)
            x = image.cols - label_size.width;

        cv::rectangle(image, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
            cc, -1);

        cv::putText(image, text, cv::Point(x, y + label_size.height),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255));
    }
    cv_show("result", image);
	return 0;
}
```

# 三、其他说明

## 1、归一化参数：

* torch里的是 ((x / 255) - mean) / std

* ncnn里是， (x - mean) * norm

  如果PyTorch 中的 `mean` 为 [0.485, 0.456, 0.406] ，`std` 为 [0.229, 0.224, 0.225]，则：

  `mean_{ncnn}` = [0.485 * 255, 0.456 * 255, 0.406 * 255]`norm_{ncnn}` = [1 / (0.229 * 255), 1 / (0.224 * 255), 1 / (0.225 * 255)]

# 2、颜色空间

* yolo模型输入是RGB
* 安卓手机bitmap是RGBA
* opencv读取图片是BGR
