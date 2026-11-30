# RISC0 海光 DCU 适配移植问题记录

## 第一部分　项目与环境信息


| 项目       | 2026-11-30 远程基线                                                                                                                                                        |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RISC0    | `/root/risc0`，分支 `dcu-v3.0.5`，提交 `4351e162130497f6f69a6f3b4d102be4d50de866`。zkVM、r0vm 均为 3.0.5，初始化前工作区干净。                                                              |
| Zeth     | `/root/zeth-v2`，分支 `main`，提交 `c3655a61a33fef8dfc711ba643c0e6aa522919ac`。其锁文件使用 crates.io 的 risc0-zkvm 3.0.5。                                                           |
| 系统与设备    | Ubuntu 22.04.5 LTS，内核 `3.10.0-957.el7.x86_64`。可见 1 张 `gfx906`，wavefront 64，显存 16368 MiB。驱动 5.6.20a，`hy-smi` 未识别商品型号。                                                   |
| DTK 与编译器 | DTK 26.04，CUDA 兼容路径 `/opt/dtk/cuda/cuda`。nvcc 报告 DCC 25.10.0-0、CUDA 12.6.77。HIP 6.3.26113，Clang 17.0.0，GCC 11.4.0，CMake 3.29.2。                                        |
| Rust     | rustc、Cargo 均为 1.89.0。初始化时在 `/root/dtk_env.sh` 第 6 行加入 `source /root/.cargo/env`，使新 SSH 会话在仓库内选中项目指定版本。系统另有 1.75.0。                                                    |
| 主要依赖     | risc0-zkp 3.0.4、risc0-sys 1.5.0、risc0-build-kernel 2.0.1、三个电路的 sys crate 4.0.2、risc0-groth16-sys 0.1.0、sppark 0.1.12、blst 0.3.15、cc 1.2.34、cust 0.3.2、cust_raw 0.11.3。 |


**构建入口。** 每次进入 `ssh rongqi` 后先执行 `source /root/dtk_env.sh` 和 `cd /root/risc0`。按清单构建 r0vm 的示例为 `cargo build --locked --release -p risc0-r0vm --features cuda`。首份实际日志显示 release 和 `-Ctarget-cpu=native`，未记录顶层命令。r0vm 将 `cuda` 转给 zkVM，再由 ZKP、RV32IM、recursion、Keccak、Groth16 的构建脚本编译各自内核。

**工作约定。** 每轮先读本记录和 Git 差异，只处理指定错误及直接关联问题。操作者负责整体编译，适配端负责最小改动、局部验证及记录。涉及密码学、warp 或同步时核对计算与执行语义。修改 registry 或 DTK 安装目录须先获同意，在源码同目录保留原件，并在本记录标明改动行号和代码差异。第三方 Cargo 依赖修复同步到容器 registry 和仓库 `third_party/` 两处，逐字节核对；每条记录先列 registry 完整路径，再列仓库路径、修改行号和原件备份。根清单的 `[patch.crates-io]` 使项目构建自动选用仓库副本。代码差异用 `+新行号`、`-原行号` 标注。结论修订或方案回退时在原编号下补记。

## 第二部分　问题汇总表


| 问题编号    | 所属组件          | 问题描述                                 | 问题类型    | 当前状态            | 验证情况                         |
| ------- | ------------- | ------------------------------------ | ------- | --------------- | ---------------------------- |
| DCU-001 | sppark 0.1.12 | 编译 all_gpus.cpp 时无法识别 cudaDeviceProp | 编译器语言模式 | 当前编译错误已解决，待功能验证 | 单包 release、DCU 枚举通过 |
| DCU-002 | cust_raw / find_cuda_helper | 未识别直接包含 libcuda.so 的目录 | 驱动库路径探测 | 当前编译错误已解决，待功能验证 | release 链接、Driver API 枚举通过 |


## 第三部分　详细问题记录

#### DCU-001：DCC 编译 all_gpus.cpp 时缺少 CUDA 类型

**1. 问题描述**　原版 `sppark 0.1.12/build.rs:127–128`（现第 131–132 行）调用 nvcc 编译 `sppark/util/all_gpus.cpp`。该文件第 1 行包含 `gpu_t.cuh`，第一个错误出现在该头文件的 `gpu_props(int)` 声明。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_165612.log:49`，同一日志第 288 行有实际 nvcc 命令。

```text
gpu_t.cuh:23:7: error: unknown type name 'cudaDeviceProp'
const cudaDeviceProp& gpu_props(int id = 0);
```

**3. 原始代码及功能**　`nvcc.file(&all_gpus).compile("sppark_cuda")` 将设备管理代码编入静态库。`gpus_t` 调用 CUDA 运行时枚举设备，按计算能力与协作启动支持筛选，供 `ngpus()`、`gpu_props()` 和 `cuda_available()` 查询。

**4. 问题分析**　DTK 的 nvcc 将 `.cpp` 默认按主机 C++ 处理。预处理实测此时没有 `__NVCC__` 和 `__CUDACC__`，`gpu_t.cuh:8` 的显式包含条件未命中，编译器也未引入 CUDA 运行时类型。复用原命令只补 `cuda_runtime.h`，类型错误消失，但同一文件仍报 `"unknown platform"`。只加 `-x cu` 即得到正确的 CUDA 宏并成功生成对象文件。

**5. 解决方案**　在 sppark 自身的 CUDA 构建分支中检测 DCC，仅为 `all_gpus.cpp` 指定 CUDA 语言模式。首版通过 `external/sppark` 整包覆盖；经确认，已撤回该副本和根清单、锁文件的改动，直接修正容器中的原依赖源码。随后按维护方式调整，将已验证的四行改动固化到 `third_party/sppark`，由 Cargo 自动选择。

**6. 改动文件与内容**

- 容器 registry 源码：`/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/sppark-0.1.12/build.rs`，已修改。
- RISC0 当前使用：`/root/risc0/third_party/sppark/build.rs`，与上面的文件逐字节一致。两处均新增第 **127–130 行**，原编译调用移至第 131–132 行。

```text
+127              // 海光 DCC 默认按主机 C++ 处理 .cpp，此处需要 CUDA 运行时类型和平台宏。
+128              if cuda_version.lines().any(|line| line.starts_with("dcc version:")) {
+129                  nvcc.flag("-x").flag("cu");
+130              }
```

原件备份为 `/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/sppark-0.1.12/build.rs.orig`，已核对与 0.1.12 发布包一致。

**7. 正确性与兼容性**　只改变一个输入文件的编译语言，设备筛选、CUDA API、有限域运算和同步逻辑均沿用原实现。普通 NVIDIA nvcc 不匹配 DCC 标识；HIP 使用另一构建分支。两平台尚未实测。

**8. 验证过程与结果**　临时清单 `/tmp/risc0-dcu001-source-gl668j8d/probe/Cargo.toml` 直接依赖 registry 的 `sppark = "=0.1.12"`。

- `RUSTFLAGS='-Ctarget-cpu=native' CC_ENABLE_DEBUG_OUTPUT=1 cargo build --manifest-path /tmp/risc0-dcu001-source-gl668j8d/probe/Cargo.toml --offline --locked --release -p sppark -vv` 通过。实际 nvcc 命令对 registry 中的 `all_gpus.cpp` 带上了 `-x cu`，生成 `libsppark_cuda.a`。
- 该静态库与 DTK 的动态 `libcudart.so.12` 链接后运行设备检查，通过。运行时符合条件的设备数为 1，`ngpus()=1`，`cuda_available()=1`。
- 当时仅清理了主项目中 sppark 的旧 release 产物。本轮用仓库版 `third_party/sppark` 再次局部 release 编译通过，实际 nvcc 命令保留 `-x cu`。

**9. 最终状态**　当前编译错误已解决，待功能验证。

#### DCU-002：cust_raw 找不到 DTK 的 CUDA 驱动库

**1. 问题描述**　`cust_raw 0.11.3/build.rs:2` 调用 `find_cuda_helper 0.2.0` 的 `include_cuda()`，在生成链接参数前退出。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_174453.log:29–30`，第 26 行给出失败的构建脚本路径。

```text
find_cuda_helper-0.2.0/src/lib.rs:12:13:
Could not find a cuda installation
```

**3. 原始代码及功能**　Linux 下，`find_cuda_lib_dirs()`（原版 `src/lib.rs:126–149`）读取 `CUDA_LIBRARY_PATH`，逐项尝试 `base/lib64` 和 `base/targets/x86_64-linux`。得到目录后，`include_cuda()` 输出 Cargo 的库搜索路径和 `dylib=cuda`；列表为空时触发第 12 行的 panic。

**4. 问题分析**　当前环境传入 `/opt/dtk/cuda/cuda/lib64:`，实际的 `libcuda.so` 就在第一个目录中。原代码却在该目录下继续查找 `lib64` 或 `targets`。用日志中的构建脚本重放，原环境退出 101；仅将该变量临时改为上一级 `/opt/dtk/cuda/cuda`，同一脚本即退出 0。由此定位为搜索层级不匹配。

**5. 解决方案**　在现有循环内识别直接含有 `libcuda.so` 的非空目录，随后继续执行原有的安装根目录探测。将修复的 helper 纳入工作区根清单，多个使用者可以共用同一实现，无需修改 DTK 环境脚本。

**6. 改动文件与内容**

- 容器 registry 源码：`/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/find_cuda_helper-0.2.0/src/lib.rs`。早期仅修正仓库副本，本次已将同一修复同步到此处。
- RISC0 当前使用：`/root/risc0/third_party/find_cuda_helper/src/lib.rs`，与上述 registry 文件逐字节一致。两处均新增第 **136–139 行**。下列 `+` 后为修改后的行号，`-` 后为原行号。

```text
+136          // DTK 的 CUDA_LIBRARY_PATH 可直接指向含有驱动库的 lib64 目录。
+137          if !base.as_os_str().is_empty() && base.join("libcuda.so").is_file() {
+138              valid_paths.push(base.clone());
+139          }
```

原件备份为 `/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/find_cuda_helper-0.2.0/src/lib.rs.orig`，已核对与 0.2.0 发布包一致。

`Cargo.toml` 末尾注册两个同版本本地依赖：

```text
+82  [patch.crates-io]
+83  find_cuda_helper = { path = "third_party/find_cuda_helper" }
+84  sppark = { path = "third_party/sppark" }
```

`Cargo.lock` 的 `-2981、-2982`（helper）和 `-8332、-8333`（sppark）移除原 registry 的 `source` 和 `checksum`。版本和依赖列表保持原值。两个目录均取自与原锁文件 SHA-256 匹配的发布包。

**7. 正确性与影响**　修改只影响非 Windows 的驱动库搜索，仍由真实 `libcuda` 提供 API。原有目录布局与库名继续有效；空项不会被新增分支当作当前目录。此次未改设备代码或密码学运算。

**8. 验证过程与结果**　临时清单 `/tmp/risc0-dcu002.rlVWu2/probe/Cargo.toml` 使用项目锁定的版本。实际执行：

```bash
p=/tmp/risc0-dcu002.rlVWu2/probe
RUSTFLAGS='-Ctarget-cpu=native' cargo build --manifest-path "$p/Cargo.toml" --locked --offline --release --bin dcu002-check -vv
ldd "$p/target/release/dcu002-check"
"$p/target/release/dcu002-check"
```

单包调用链构建通过。`ldd` 指向 `/opt/dtk/cuda/cuda/lib64/libcuda.so.1`，实机输出 `cuInit=CUDA_SUCCESS cuDeviceGetCount=CUDA_SUCCESS devices=1`。同一 build script 对直接库目录、DTK 根目录、传统 `lib64` 和 `targets/x86_64-linux` 布局均返回 0。在本机无默认 CUDA 安装的条件下，缺失路径和空路径均返回 101。

双份同步后，使用未配置路径覆盖的临时清单执行 `cargo build --offline --locked --release --manifest-path /tmp/risc0-dual-source.8ESbEA/Cargo.toml -vv`。编译日志确认 helper 来自 registry，生成的程序调用 Driver API 成功并枚举到 1 张 DCU。另在 RISC0 根目录用 `cargo tree` 核实，两项依赖均解析至 `/root/risc0/third_party/`。

**9. 最终状态**　当前编译错误已解决，待功能验证。已验证到 Driver API 的实际链接与设备枚举。

## 第四部分　当前移植进度与遗留问题

sppark 的 CUDA 编译和设备枚举已通过。cust_raw 已链接 DTK 驱动库并枚举到 1 张 DCU。ZKP、RV32IM、recursion、Keccak、Groth16 的完整编译、r0vm 最终链接、Zeth 集成及证明生成与 receipt 验证仍待实测。下一轮从操作者提供的新错误继续。
