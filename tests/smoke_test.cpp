#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "flex_kv/version.h"

TEST(SmokeTest, EnvironmentWorks) {
    EXPECT_EQ(std::string(flex_kv::kVersion), "0.1.0");
}

// 第 0 关实验：想再次测试 ASan 抓越界时，可以把下面这段取消注释运行。
/*
TEST(SmokeTest, AsanDemoCatchOverflow) {
    int* arr = new int[4];
    arr[4] = 42;  // 故意越界写入（合法下标只有 0~3）
    delete[] arr;
}
*/
