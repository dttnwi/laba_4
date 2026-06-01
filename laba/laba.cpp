#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>

using namespace sycl;


void cpu_scale(const std::vector<float>& A, std::vector<float>& B, float k) {
    for (int i = 0; i < A.size(); i++) {
        B[i] = A[i] * k;
    }
}

void cpu_threshold(const std::vector<unsigned char>& img,
    std::vector<unsigned char>& out,
    int T) {
    for (int i = 0; i < img.size(); i++) {
        if (img[i] > T)
            out[i] = 255;
        else
            out[i] = 0;
    }
}

int main() {
    sycl::queue q(sycl::default_selector_v);

    std::cout << "Device: "
        << q.get_device().get_info<sycl::info::device::name>()
        << std::endl;

    const int N = 1000000;
    float k = 2.5f;

    std::vector<float> A(N), B_cpu(N), B_gpu(N);

    for (int i = 0; i < N; i++)
        A[i] = i;

    cpu_scale(A, B_cpu, k);

    {
        sycl::buffer<float> bufA(A.data(), sycl::range<1>(N));
        sycl::buffer<float> bufB(B_gpu.data(), sycl::range<1>(N));

        q.submit([&](sycl::handler& h) {
            auto a = bufA.get_access<sycl::access::mode::read>(h);
            auto b = bufB.get_access<sycl::access::mode::write>(h);

            h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
                b[i] = a[i] * k;
                });
            });
    }

    q.wait();

    const int W = 1024;
    const int H = 1024;
    const int SIZE = W * H;
    int T = 128;

    std::vector<unsigned char> img(SIZE), img_cpu(SIZE), img_gpu(SIZE);

    for (int i = 0; i < SIZE; i++)
        img[i] = i % 256;

    cpu_threshold(img, img_cpu, T);

    {
        sycl::buffer<unsigned char, 2> bufImg(img.data(), sycl::range<2>(H, W));
        sycl::buffer<unsigned char, 2> bufOut(img_gpu.data(), sycl::range<2>(H, W));

        q.submit([&](sycl::handler& h) {
            auto in = bufImg.get_access<sycl::access::mode::read>(h);
            auto out = bufOut.get_access<sycl::access::mode::write>(h);

            h.parallel_for(sycl::range<2>(H, W), [=](sycl::id<2> idx) {
                int y = idx[0];
                int x = idx[1];

                if (in[y][x] > T)
                    out[y][x] = 255;
                else
                    out[y][x] = 0;
                });
            });
    }

    q.wait();

    std::cout << "Done" << std::endl;

    std::cin.get();
}