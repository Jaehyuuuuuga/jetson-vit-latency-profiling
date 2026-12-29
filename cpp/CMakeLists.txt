cmake_minimum_required(VERSION 3.17)
project(trt_pipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)   # 최적화(-O3)를 켠 빌드. 시간 측정용이므로 기본값으로 둔다
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)   # 이미지 읽기와 리사이즈
find_package(CUDAToolkit REQUIRED)                                # GPU 메모리 할당과 복사

add_executable(pipeline pipeline.cpp)
target_include_directories(pipeline PRIVATE ${OpenCV_INCLUDE_DIRS})
# nvinfer: TensorRT 실행 라이브러리, stdc++fs: 폴더 안의 파일 목록을 읽는 데 필요(g++ 9)
target_link_libraries(pipeline PRIVATE nvinfer CUDA::cudart ${OpenCV_LIBS} stdc++fs)