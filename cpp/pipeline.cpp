// 이미지 한 장이 검출 결과가 되기까지를 C++로 실행하고, 단계별 시간을 잰다.
// scripts/profile_pipeline.py 와 같은 일곱 단계로 나눠 비교할 수 있게 했다.
//
//   준비 (CPU)   1 디코드    이미지 파일을 읽어 픽셀로 푼다
//                2 리사이즈  640x640으로 바꾼다
//                3 정규화    BGR->RGB, 0~1, 평균/표준편차 정규화, 채널 순서(HWC->CHW) 변경
//   실행 (GPU)   4 업로드    전처리 결과를 GPU의 입력 버퍼로 복사
//                5 추론      TensorRT 엔진 실행
//                6 다운로드  출력을 GPU에서 CPU로 복사
//                7 후처리    점수 기준을 넘는 검출만 골라 정리
//
// 사용법:
//   ./pipeline <엔진 파일> <이미지 폴더> [이미지 수=300] [검출 JSON]
//              [--pre=basic|fused] [--mem=copy|shared] [--run=serial|overlap] [--slots=2]
//
// --pre  3번 정규화를 어떻게 할지
//   basic   단계를 하나씩 따로 실행한다. 이미지 전체를 여러 번 훑는다 (기본값)
//   fused   픽셀마다 필요한 계산을 한 번에 해서, 이미지를 한 번만 훑는다
//
// --mem  CPU와 GPU 사이에서 입출력을 어떻게 주고받을지
//   copy    CPU 버퍼와 GPU 버퍼를 따로 두고 cudaMemcpy로 복사한다 (기본값)
//   shared  CPU와 GPU가 같은 메모리를 본다. Jetson은 CPU와 GPU가 물리 메모리를 함께 쓰므로,
//           전처리 결과를 그 메모리에 바로 쓰고 엔진 출력도 거기서 바로 읽는다. 복사가 없다
//
// --run  준비와 실행을 어떤 순서로 돌릴지
//   serial   한 장의 준비와 실행을 끝낸 뒤 다음 장을 시작한다 (기본값)
//   overlap  준비를 별도 스레드가 맡는다. GPU가 한 장을 추론하는 동안 CPU는 다음 장을 준비한다
//
// --slots  overlap에서 동시에 다룰 수 있는 이미지 수 (기본값 2: 추론 중인 한 장 + 준비해 둔 한 장).
//          늘리면 준비가 더 앞서 나가지만, 준비된 이미지가 줄을 서서 기다리는 시간이 길어진다
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static const int kSize = 640;                 // 모델 입력 한 변의 크기
static const int kQueries = 300;              // 모델이 내는 검출 수
static const float kScoreThr = 0.3f;          // 후처리에서 남길 점수 하한
static const float kMean[3] = {0.485f, 0.456f, 0.406f};   // RGB 순서
static const float kStd[3] = {0.229f, 0.224f, 0.225f};
static const char* kStages[7] = {"디코드", "리사이즈", "정규화", "업로드", "추론", "다운로드", "후처리"};

// 모델의 라벨 번호(0~79)를 COCO의 카테고리 id로 바꾸는 표
static const int kCocoIds[80] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                                 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
                                 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};

// TensorRT가 내는 메시지를 받는 창구. 경고 이상만 출력한다.
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "[TensorRT] %s\n", msg);
    }
};

struct Detection {
    int label;
    float score;
    float box[4];   // x1, y1, x2, y2 (원본 이미지 좌표)
};

// 이미지 한 장의 전처리 결과를 담는 칸. 준비 스레드가 채우고 실행 스레드가 비운다.
struct Slot {
    float* input = nullptr;    // 전처리 결과 (3 x 640 x 640). CPU에서 쓰는 주소
    void* device = nullptr;    // shared 방식에서, 같은 메모리를 가리키는 GPU 쪽 주소
    size_t index = 0;          // 몇 번째 이미지인지
    int width = 0, height = 0; // 원본 크기
    double start = 0;          // 준비를 시작한 시각
    double prep[3] = {0, 0, 0};// 디코드, 리사이즈, 정규화에 걸린 시간
};

// 스레드 사이에서 칸 번호를 주고받는 줄. 꽉 차면 넣는 쪽이, 비면 꺼내는 쪽이 기다린다.
class Channel {
public:
    explicit Channel(size_t capacity) : capacity_(capacity) {}
    void push(int v) {
        std::unique_lock<std::mutex> lock(m_);
        notFull_.wait(lock, [&] { return q_.size() < capacity_; });
        q_.push_back(v);
        notEmpty_.notify_one();
    }
    // 꺼낼 것이 없고 close()가 불렸으면 false
    bool pop(int& v) {
        std::unique_lock<std::mutex> lock(m_);
        notEmpty_.wait(lock, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return false;
        v = q_.front();
        q_.pop_front();
        notFull_.notify_one();
        return true;
    }
    void close() {
        std::lock_guard<std::mutex> lock(m_);
        closed_ = true;
        notEmpty_.notify_all();
    }

private:
    std::mutex m_;
    std::condition_variable notFull_, notEmpty_;
    std::deque<int> q_;
    size_t capacity_;
    bool closed_ = false;
};

// 3번 정규화, 기본 형태: OpenCV 함수를 하나씩 호출한다. 호출마다 이미지 전체를 한 번씩 훑고,
// 중간 결과(rgb, f32)를 메모리에 새로 만든다.
static void normalizeBasic(const cv::Mat& small, float* out) {
    cv::Mat rgb, f32;
    cv::cvtColor(small, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f32, CV_32FC3, 1.0 / 255.0);
    cv::subtract(f32, cv::Scalar(kMean[0], kMean[1], kMean[2]), f32);
    cv::divide(f32, cv::Scalar(kStd[0], kStd[1], kStd[2]), f32);
    // HWC -> CHW: 채널별로 떼어 out 버퍼의 세 구역에 쓴다
    std::vector<cv::Mat> planes = {cv::Mat(kSize, kSize, CV_32FC1, out),
                                   cv::Mat(kSize, kSize, CV_32FC1, out + kSize * kSize),
                                   cv::Mat(kSize, kSize, CV_32FC1, out + 2 * kSize * kSize)};
    cv::split(f32, planes);
}

// 3번 정규화, 합친 형태: (픽셀/255 - 평균)/표준편차 는 픽셀*a + b 꼴이다 (a = 1/(255*표준편차), b = -평균/표준편차).
// a, b를 채널마다 미리 구해 두고, 픽셀을 한 번만 읽어 최종 위치에 바로 쓴다. 중간 결과를 만들지 않는다.
static void normalizeFused(const cv::Mat& small, float* out) {
    float a[3], b[3];
    for (int c = 0; c < 3; ++c) {
        a[c] = 1.0f / (255.0f * kStd[c]);
        b[c] = -kMean[c] / kStd[c];
    }
    float* r = out;                       // CHW의 첫 구역: R
    float* g = out + kSize * kSize;       // 둘째 구역: G
    float* bl = out + 2 * kSize * kSize;  // 셋째 구역: B
    for (int y = 0; y < kSize; ++y) {
        const uint8_t* px = small.ptr<uint8_t>(y);   // 이 줄의 픽셀들. B, G, R 순서로 3바이트씩
        const int row = y * kSize;
        for (int x = 0; x < kSize; ++x) {
            bl[row + x] = px[3 * x + 0] * a[2] + b[2];
            g[row + x] = px[3 * x + 1] * a[1] + b[1];
            r[row + x] = px[3 * x + 2] * a[0] + b[0];
        }
    }
}

static double nowMs() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "실패: %s\n", what);
        std::exit(1);
    }
}

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    double pos = p * (v.size() - 1);
    size_t lo = static_cast<size_t>(pos);
    size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

static double mean(const std::vector<double>& v) {
    double sum = 0;
    for (double x : v) sum += x;
    return sum / v.size();
}

// 준비 (1~3번): 이미지 파일 하나를 읽어 칸에 전처리 결과를 채운다. CPU만 쓴다.
static void prepare(const std::string& file, size_t index, bool fused, Slot& slot) {
    slot.index = index;
    slot.start = nowMs();

    cv::Mat bgr = cv::imread(file, cv::IMREAD_COLOR);   // 1 디코드: OpenCV는 BGR 순서로 읽는다
    check(!bgr.empty(), file.c_str());
    const double t1 = nowMs();

    cv::Mat small;                                      // 2 리사이즈
    cv::resize(bgr, small, cv::Size(kSize, kSize), 0, 0, cv::INTER_LINEAR);
    const double t2 = nowMs();

    if (fused) normalizeFused(small, slot.input);       // 3 정규화
    else normalizeBasic(small, slot.input);
    const double t3 = nowMs();

    slot.width = bgr.cols;
    slot.height = bgr.rows;
    slot.prep[0] = t1 - slot.start;
    slot.prep[1] = t2 - t1;
    slot.prep[2] = t3 - t2;
}

int main(int argc, char** argv) {
    // "--"로 시작하는 것은 옵션, 나머지는 순서대로 읽는 인자
    std::vector<std::string> pos;
    std::string pre = "basic", mem = "copy", run = "serial";
    int slotsOpt = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--pre=", 0) == 0) pre = arg.substr(6);
        else if (arg.rfind("--mem=", 0) == 0) mem = arg.substr(6);
        else if (arg.rfind("--run=", 0) == 0) run = arg.substr(6);
        else if (arg.rfind("--slots=", 0) == 0) slotsOpt = std::atoi(arg.substr(8).c_str());
        else pos.push_back(arg);
    }
    if (pos.size() < 2 || (pre != "basic" && pre != "fused") || (mem != "copy" && mem != "shared") ||
        (run != "serial" && run != "overlap") || slotsOpt < 2 || slotsOpt > 8) {
        std::fprintf(stderr, "사용법: %s <엔진 파일> <이미지 폴더> [이미지 수=300] [검출 JSON] "
                             "[--pre=basic|fused] [--mem=copy|shared] [--run=serial|overlap] [--slots=2..8]\n", argv[0]);
        return 1;
    }
    const std::string enginePath = pos[0];
    const std::string imageDir = pos[1];
    const int limit = pos.size() > 2 ? std::atoi(pos[2].c_str()) : 300;
    const std::string dumpPath = pos.size() > 3 ? pos[3] : "";
    const bool fused = (pre == "fused");
    const bool shared = (mem == "shared");
    const bool overlap = (run == "overlap");
    const int warmup = 20;   // 통계에서 뺄 앞쪽 이미지 수

    // CPU 메모리를 GPU에서도 볼 수 있게 하는 설정. 다른 CUDA 호출보다 먼저 해야 한다
    if (shared) cudaSetDeviceFlags(cudaDeviceMapHost);

    // ---- 이미지 목록. COCO 파일 이름은 id를 0으로 채운 숫자라, 이름순이 곧 id순이다
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(imageDir))
        if (e.path().extension() == ".jpg") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    check(!files.empty(), "이미지 폴더에 .jpg 가 없음");
    if (limit > 0 && static_cast<int>(files.size()) > limit + warmup) files.resize(limit + warmup);

    // ---- 엔진 불러오기
    std::ifstream f(enginePath, std::ios::binary);
    check(f.good(), "엔진 파일을 열 수 없음");
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    check(engine != nullptr, "엔진 역직렬화");
    std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
    check(context != nullptr, "실행 컨텍스트 생성");

    // ---- 입출력 버퍼. 엔진이 정한 순서(바인딩 번호)대로 GPU 메모리 주소를 넘겨야 한다
    const int iImages = engine->getBindingIndex("images");
    const int iSizes = engine->getBindingIndex("orig_target_sizes");
    const int iLabels = engine->getBindingIndex("labels");
    const int iBoxes = engine->getBindingIndex("boxes");
    const int iScores = engine->getBindingIndex("scores");
    check(iImages >= 0 && iSizes >= 0 && iLabels >= 0 && iBoxes >= 0 && iScores >= 0, "입출력 이름 찾기");
    check(engine->getBindingDataType(iLabels) == nvinfer1::DataType::kINT32, "labels 가 int32 가 아님");
    check(engine->getBindingDataType(iSizes) == nvinfer1::DataType::kINT32, "orig_target_sizes 가 int32 가 아님");

    const size_t nImages = 3 * kSize * kSize * sizeof(float);
    const size_t nSizes = 2 * sizeof(int32_t);
    const size_t nLabels = kQueries * sizeof(int32_t);
    const size_t nBoxes = kQueries * 4 * sizeof(float);
    const size_t nScores = kQueries * sizeof(float);

    std::vector<void*> bindings(engine->getNbBindings(), nullptr);

    // shared 방식: CPU 메모리를 잡고(고정 메모리), 같은 메모리를 가리키는 GPU 쪽 주소를 함께 받는다
    auto allocShared = [](size_t bytes, void** device) -> void* {
        void* host = nullptr;
        check(cudaHostAlloc(&host, bytes, cudaHostAllocMapped) == cudaSuccess, "cudaHostAlloc");
        check(cudaHostGetDevicePointer(device, host, 0) == cudaSuccess, "cudaHostGetDevicePointer");
        return host;
    };

    // 전처리 결과를 담는 칸들. serial은 한 칸이면 되고, overlap은 추론 중인 칸과 준비하는 칸이 따로 있어야 한다.
    // 준비 스레드는 빈 칸이 있어야 다음 장을 시작하므로, 칸 수가 곧 "얼마나 앞서 준비해 둘지"를 정한다
    const int numSlots = overlap ? slotsOpt : 1;
    std::vector<Slot> slots(numSlots);
    std::vector<std::vector<float>> slotBufs(numSlots);
    for (int i = 0; i < numSlots; ++i) {
        if (shared) {
            slots[i].input = static_cast<float*>(allocShared(nImages, &slots[i].device));
        } else {
            slotBufs[i].resize(3 * kSize * kSize);
            slots[i].input = slotBufs[i].data();
        }
    }

    // 크기 입력과 출력 버퍼는 실행 스레드만 쓰므로 하나씩이면 된다
    int32_t* sizes = nullptr;
    int32_t* labels = nullptr;
    float* boxes = nullptr;
    float* scores = nullptr;
    std::vector<float> boxesBuf, scoresBuf;
    std::vector<int32_t> sizesBuf, labelsBuf;
    if (shared) {
        sizes = static_cast<int32_t*>(allocShared(nSizes, &bindings[iSizes]));
        labels = static_cast<int32_t*>(allocShared(nLabels, &bindings[iLabels]));
        boxes = static_cast<float*>(allocShared(nBoxes, &bindings[iBoxes]));
        scores = static_cast<float*>(allocShared(nScores, &bindings[iScores]));
    } else {
        check(cudaMalloc(&bindings[iImages], nImages) == cudaSuccess, "cudaMalloc");
        check(cudaMalloc(&bindings[iSizes], nSizes) == cudaSuccess, "cudaMalloc");
        check(cudaMalloc(&bindings[iLabels], nLabels) == cudaSuccess, "cudaMalloc");
        check(cudaMalloc(&bindings[iBoxes], nBoxes) == cudaSuccess, "cudaMalloc");
        check(cudaMalloc(&bindings[iScores], nScores) == cudaSuccess, "cudaMalloc");
        sizesBuf.resize(2); labelsBuf.resize(kQueries); boxesBuf.resize(kQueries * 4); scoresBuf.resize(kQueries);
        sizes = sizesBuf.data(); labels = labelsBuf.data(); boxes = boxesBuf.data(); scores = scoresBuf.data();
    }

    std::vector<Detection> dets;
    dets.reserve(kQueries);

    std::vector<std::vector<double>> times(7);
    std::vector<double> latency;    // 한 장의 지연: 준비 시작부터 후처리 끝까지
    std::vector<double> interval;   // 처리 간격: 앞 장이 끝난 뒤 이 장이 끝날 때까지
    double lastDone = 0;

    FILE* dump = nullptr;
    if (!dumpPath.empty()) {
        dump = std::fopen(dumpPath.c_str(), "w");
        check(dump != nullptr, "검출 JSON 파일을 열 수 없음");
        std::fputc('[', dump);
    }
    bool firstDump = true;

    // 실행 (4~7번): 칸 하나를 받아 추론하고 결과를 정리한다
    auto execute = [&](Slot& slot) {
        double t[5];
        t[0] = nowMs();

        // 4 업로드: shared 방식은 준비 단계에서 이미 GPU가 보는 메모리에 썼으므로, 그 주소를 엔진에 알려 주기만 한다
        sizes[0] = slot.width;
        sizes[1] = slot.height;
        if (shared) {
            bindings[iImages] = slot.device;
        } else {
            check(cudaMemcpy(bindings[iImages], slot.input, nImages, cudaMemcpyHostToDevice) == cudaSuccess, "업로드");
            check(cudaMemcpy(bindings[iSizes], sizes, nSizes, cudaMemcpyHostToDevice) == cudaSuccess, "업로드");
        }
        t[1] = nowMs();

        // 5 추론: 끝날 때까지 기다렸다가 돌아온다
        check(context->executeV2(bindings.data()), "executeV2");
        t[2] = nowMs();

        // 6 다운로드: shared 방식은 엔진이 쓴 메모리를 그대로 읽으면 된다
        if (!shared) {
            check(cudaMemcpy(labels, bindings[iLabels], nLabels, cudaMemcpyDeviceToHost) == cudaSuccess, "다운로드");
            check(cudaMemcpy(boxes, bindings[iBoxes], nBoxes, cudaMemcpyDeviceToHost) == cudaSuccess, "다운로드");
            check(cudaMemcpy(scores, bindings[iScores], nScores, cudaMemcpyDeviceToHost) == cudaSuccess, "다운로드");
        }
        t[3] = nowMs();

        // 7 후처리
        dets.clear();
        for (int i = 0; i < kQueries; ++i) {
            if (!(scores[i] >= kScoreThr)) continue;   // 기준 미만과 NaN을 함께 거른다 (NaN은 어떤 비교도 거짓)
            Detection d;
            d.label = labels[i];
            d.score = scores[i];
            for (int k = 0; k < 4; ++k) d.box[k] = boxes[i * 4 + k];
            dets.push_back(d);
        }
        t[4] = nowMs();

        if (static_cast<int>(slot.index) >= warmup) {
            for (int s = 0; s < 3; ++s) times[s].push_back(slot.prep[s]);
            for (int s = 0; s < 4; ++s) times[3 + s].push_back(t[s + 1] - t[s]);
            latency.push_back(t[4] - slot.start);
            interval.push_back(t[4] - lastDone);
        }
        lastDone = t[4];

        // 정확도 평가용: 300개 전부를 COCO 형식으로 저장 (시간 측정 구간 밖)
        if (dump) {
            const long imageId = std::stol(fs::path(files[slot.index]).stem().string());
            for (int i = 0; i < kQueries; ++i) {
                if (labels[i] < 0 || labels[i] >= 80) continue;
                const float* b = &boxes[i * 4];
                std::fprintf(dump, "%s{\"image_id\":%ld,\"category_id\":%d,\"bbox\":[%.2f,%.2f,%.2f,%.2f],\"score\":%.5f}",
                             firstDump ? "" : ",", imageId, kCocoIds[labels[i]], b[0], b[1], b[2] - b[0], b[3] - b[1], scores[i]);
                firstDump = false;
            }
        }
    };

    lastDone = nowMs();
    if (!overlap) {
        // 한 장씩: 준비가 끝나면 실행하고, 그 뒤에 다음 장으로 간다
        for (size_t n = 0; n < files.size(); ++n) {
            prepare(files[n], n, fused, slots[0]);
            execute(slots[0]);
        }
    } else {
        // 겹치기: 준비 스레드가 빈 칸을 받아 채워서 ready에 넣고, 실행 스레드(여기)가 꺼내 쓴 뒤 칸을 돌려준다
        Channel freeSlots(numSlots), ready(numSlots);
        for (int i = 0; i < numSlots; ++i) freeSlots.push(i);

        std::thread producer([&] {
            for (size_t n = 0; n < files.size(); ++n) {
                int id = -1;
                freeSlots.pop(id);                 // 빈 칸이 날 때까지 기다린다
                prepare(files[n], n, fused, slots[id]);
                ready.push(id);                    // 실행 스레드가 꺼내 갈 수 있게 줄에 넣는다
            }
            ready.close();                         // 더 넣을 것이 없음을 알린다
        });

        int id = -1;
        while (ready.pop(id)) {
            execute(slots[id]);
            freeSlots.push(id);
        }
        producer.join();
    }

    if (dump) {
        std::fputc(']', dump);
        std::fclose(dump);
    }

    // ---- 결과 표
    const size_t count = times[0].size();
    std::vector<double> total(count, 0.0);
    for (int s = 0; s < 7; ++s)
        for (size_t i = 0; i < count; ++i) total[i] += times[s][i];
    const double medTotal = percentile(total, 0.5);

    std::printf("엔진: %s\n전처리: %s, 메모리: %s, 실행: %s (칸 %d개)\n이미지 %zu장 (앞 %d장은 통계에서 제외), 단위 ms\n\n",
                enginePath.c_str(), pre.c_str(), mem.c_str(), run.c_str(), numSlots, count, warmup);
    std::printf("%-12s %8s %8s %8s %6s\n", "단계", "중앙값", "평균", "99%", "비중");
    for (int s = 0; s < 7; ++s) {
        const double med = percentile(times[s], 0.5);
        std::printf("%-12s %8.2f %8.2f %8.2f %5.0f%%\n", kStages[s], med, mean(times[s]), percentile(times[s], 0.99), med / medTotal * 100);
    }
    std::printf("%-12s %8.2f %8.2f %8.2f\n", "단계 합계", medTotal, mean(total), percentile(total, 0.99));
    // 단계 합계는 한 장에 들인 일의 양이다. overlap에서는 준비와 실행이 동시에 돌아서, 실제로 걸린 시간은 아래 두 줄로 본다
    std::printf("\n%-12s %8.2f %8.2f %8.2f   (%.1f장/초)\n", "처리 간격", percentile(interval, 0.5), mean(interval),
                percentile(interval, 0.99), 1000.0 / mean(interval));
    std::printf("%-12s %8.2f %8.2f %8.2f   (준비 시작부터 후처리 끝까지)\n", "한 장의 지연", percentile(latency, 0.5), mean(latency),
                percentile(latency, 0.99));
    if (!dumpPath.empty()) std::printf("\n검출 결과 저장: %s\n", dumpPath.c_str());

    for (int i = 0; i < numSlots; ++i)
        if (shared) cudaFreeHost(slots[i].input);
    if (shared) {
        cudaFreeHost(sizes); cudaFreeHost(labels); cudaFreeHost(boxes); cudaFreeHost(scores);
    } else {
        for (void* p : bindings) cudaFree(p);
    }
    return 0;
}