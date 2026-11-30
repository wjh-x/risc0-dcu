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
| DCU-003 | circom-witnesscalc 0.2.1 / prost-build | 构建脚本找不到 protoc | 主机构建工具发现 | 当前编译错误已解决，待功能验证 | 单包 release、两个协议类型编解码通过 |
| DCU-004 | sppark / risc0-groth16-sys | mont_t.cuh 的默认字数引用同名形参 | C++ 默认参数作用域 | 当前编译错误已解决，待功能验证 | 两份 BN254 头文件编译通过；原 ffi.cu 其余错误待处理 |
| DCU-005 | risc0-groth16-sys | 写公开输入时主机函数调用设备版 `to()` | CUDA 编译阶段 | 当前编译错误已解决，待功能验证 | DCC 探针及 JSON 对照通过，ffi.cu 已越过首错 |
| DCU-006 | sppark / Groth16 | MSM 结果与点默认构造不可用 | CUDA 构造函数属性 | 当前编译错误已解决，待功能验证 | 两份源码的 DCU 探针、布局、文件往返通过 |
| DCU-007 | risc0-groth16-sys | 点 C 校正项的主机标量乘法被当作设备调用 | CUDA 编译阶段 | 当前编译错误已解决，待功能验证 | 22 组 BN254 点运算对照通过，原诊断消失 |
| DCU-008 | sppark / Groth16 | 系数数组的标量成员不可由主机默认构造 | CUDA 构造函数属性 | 当前编译错误已解决，待功能验证 | 两份源码的 DCU 系数分组、索引和文件往返通过 |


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

#### DCU-003：circom-witnesscalc 生成协议代码时找不到 protoc

**1. 问题描述**　`risc0-r0vm/cuda → risc0-zkvm → risc0-groth16 → circom-witnesscalc 0.2.1`。失败点在容器 `/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/circom-witnesscalc-0.2.1/build.rs:8`。本次修正主机构建环境，两份第三方源码均无需改动。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_185213.log:440–448`，第 443 行给出实际构建脚本，第 445 行显示正在处理 `protos/messages.proto`。

```text
error: failed to run custom build command for `circom-witnesscalc v0.2.1`
Error: Custom { kind: NotFound, error: "Could not find `protoc`. …" }
```

**3. 原始代码及功能**　`build.rs:8、10` 分别调用 `prost_build::compile_protos` 处理 `messages.proto` 和 `vm.proto`。生成的 Rust 消息类型由 `src/lib.rs:31、34` 引入，用于读写计算图与 VM 元数据。

**4. 问题分析**　`prost-build 0.13.5/src/config.rs:1251–1255` 优先取 `PROTOC`，未设置时从 `PATH` 执行 `protoc`。出错环境中前者未设置，后者找不到命令。容器已有 PyTorch 随附的 `libprotoc 3.13.0`。用第 443 行的原脚本、相同输入和空输出目录重放，默认环境退出 1；仅显式指定这个可执行文件，脚本退出 0。

**5. 解决方案**　在现有 DTK 环境脚本中设置后备 `PROTOC`。显式指定的编译器优先，其次使用 `PATH` 中的编译器，仅在两者均未提供时选用容器内已验证的版本。

**6. 改动文件与内容**

- 容器生效文件为 `/root/dtk_env.sh`，原件为 `/root/dtk_env.sh.before-DCU-003`。在原第 6 行之后追加以下配置，第 7 行为空行。
- 仓库重放补丁为 `/root/risc0/patches/dcu-003-protoc-env.patch`。已用 `patch --fuzz=0 -p1` 对原件副本重放，与生效文件逐字节一致。

```text
+8  # 未指定 protoc 且 PATH 中找不到时，使用容器内 PyTorch 随附的主机编译器。
+9  if [ -z "${PROTOC:-}" ] && ! command -v protoc >/dev/null 2>&1 && \
+10     [ -x /usr/local/lib/python3.11/site-packages/torch/bin/protoc ]; then
+11      export PROTOC=/usr/local/lib/python3.11/site-packages/torch/bin/protoc
+12  fi
```

**7. 正确性与影响**　沿用上游的协议定义、生成流程和 Rust 依赖版本，未改变见证计算或 DCU 内核。项目 CI 的 `.github/actions/protoc/action.yml` 使用 31.1；本轮验证仅覆盖现有 3.13.0 对上述两份协议的支持。其他环境可通过 `PROTOC` 或 `PATH` 指定其可用编译器。

**8. 验证过程与结果**　新 SSH 会话执行 `source /root/dtk_env.sh` 后，`"$PROTOC" --version` 返回 `libprotoc 3.13.0`。原脚本成功生成两个协议模块及 `bindings.rs`；显式 `PROTOC` 和已有 `PATH` 编译器的优先级也分别通过检测。根 workspace 默认依赖图无法用 `-p` 直接选中该可选 crate，改用临时清单并逐项比对项目锁定版本：

```bash
p=/tmp/risc0-dcu003.9dm73B/probe/Cargo.toml
export RUSTFLAGS='-Ctarget-cpu=native' CARGO_TARGET_DIR=/root/risc0/target
cargo build --manifest-path "$p" --offline --locked --release -p circom-witnesscalc --lib
cargo run --manifest-path "$p" --offline --locked --release --bin dcu003-protocol-check
```

两条命令均退出 0。`BigUInt` 的小端字节 `34 12` 编码为 `0a 02 34 12`，`VmMd.main_template_id = 150` 编码为 `08 96 01`。两组字节均可解码回原值。

**9. 最终状态**　当前编译错误已解决，待功能验证。单包和协议编解码已验证，整体证明生成与 receipt 验证仍待实测。

#### DCU-004：sppark Montgomery 模板的默认字数被同名形参遮蔽

**1. 问题描述**　`risc0-groth16-sys 0.1.0` 编译 `kernels/cuda/ffi.cu:6` 时，经 `ff/alt_bn128-fp2.hpp:8 → ff/alt_bn128.hpp:51` 引入 `sppark 0.1.12` 的设备端 `ff/mont_t.cuh`。四个函数声明均写了 `size_t n=n`。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_190452.log:194–205`。第 2764 行是实际 Groth16 编译命令。本日志没有 DCU-003 的缺失 protoc 诊断。

```text
mont_t.cuh:49:39: error: default argument references parameter 'n'
                             size_t n=n)
                                      ^
```

**3. 原始代码及功能**　类成员 `n=(N+31)/32` 表示域元素占用的 32 位字数。设备函数 `mul_n`、`cmad_n`、`cadd_n` 用给定字数执行分字乘法、带进位乘加和加法；嵌套类的 `wide_t::mad_row` 累加一行部分积。调用者既有省略长度的调用（如第 117、119 行），也有显式传入 `2*n-2`、`n-2` 或 `n-i-1` 的调用（第 128、152、157 行）。

**4. 问题分析**　形参声明后，同名形参遮蔽类成员。DCC 的 C++ 前端将默认表达式中未限定的 `n` 绑定到形参，而形参值不能用作这里的默认实参。独立编译真实 BN254 头文件也在原第 49、58、70、100 行报出相同错误，触发点在设备模板解析阶段。

**5. 解决方案**　将四处默认值显式限定为 `mont_t::n`。包括嵌套类中的声明在内，这一写法取当前模板实例的字数。保留形参名及函数体，使显式传入的长度继续生效。

历史资料《risc0项目移植1》的截图中，`mul_n`、`cmad_n` 写作 `size_t n1=n`，循环也改用 `j<n1`。完整地重命名形参可得到相同的长度语义。本次用 `mont_t::n` 明确默认值，可保留函数体原样。例如 BN254 默认处理 8 个字，第 152 行传入 `n-2` 时，`mul_n` 实际处理 6 个字。

**6. 改动文件与内容**

- 容器 registry 源码为 `/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/sppark-0.1.12/sppark/ff/mont_t.cuh`，同目录原件为 `mont_t.cuh.orig`，已与 0.1.12 发布包核对。
- RISC0 构建使用 `/root/risc0/third_party/sppark/sppark/ff/mont_t.cuh`。两份修正后的文件逐字节一致。第 43 行补充中文注释；下列行号在修改前后相同。

```text
-43  static const size_t n = (N+31)/32;
+43  static const size_t n = (N+31)/32;  // 完整域元素的 32 位字数，供下方默认参数使用。
-49  size_t n=n)
+49  size_t n = mont_t::n)
-58  size_t n=n)
+58  size_t n = mont_t::n)
-70  static inline void cadd_n(uint32_t* acc, const uint32_t* a, size_t n=n)
+70  static inline void cadd_n(uint32_t* acc, const uint32_t* a, size_t n = mont_t::n)
-100  const uint32_t* a, uint32_t bi, size_t n=n)
+100  const uint32_t* a, uint32_t bi, size_t n = mont_t::n)
```

**7. 正确性与兼容性**　BN254 的基域和标量域均实例化 `mont_t<254,...>`，默认长度为 8 个 32 位字。显式实参、循环边界、进位链、Montgomery 常数及 PTX 均沿用原实现。修改使用标准 C++ 类作用域限定；NVIDIA 设备端未实测。数值验证的实际边界见下。

**8. 验证过程与结果**　临时目录为 `/tmp/risc0-dcu004.HCxN2c`。探针 `header.cu` 包含真实 `ff/alt_bn128.hpp`，并在设备编译阶段断言 Fp、Fr 均为 254 位、各占 8 个字。

```bash
w=/tmp/risc0-dcu004.HCxN2c
idx=/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f
nvcc -arch=native -I /root/risc0/third_party/sppark/sppark -I "$idx/blst-0.3.15/blst/src" -c "$w/header.cu" -o "$w/workspace.o"
nvcc -arch=native -I "$idx/sppark-0.1.12/sppark" -I "$idx/blst-0.3.15/blst/src" -c "$w/header.cu" -o "$w/registry.o"
```

- 修改前同一探针复现四条错误；修改后两次编译均退出 0，生成对象文件。
- 在 `/root/risc0/risc0/groth16-sys` 重放日志第 2764 行命令，仅将 `-o` 指向临时目录。四处默认参数诊断全部消失；翻译单元仍退出 1，下一处是 `groth16_prover.cuh:89` 的 `v.to()` 从主机侧调用设备函数。输出见 `$w/ffi-after.log`。
- 用实际 Fp、Fr 运算构造了 16 组向量，拟与 Python 整数参考值比较加、乘、平方。编译 `$w/field.cu` 时 DCC 在 `NV ptx asm transform` 阶段收到段错误（`$w/field-build.log`），未生成测试程序，数值对照未执行。

**9. 最终状态**　当前编译错误已解决，待功能验证。已验证默认参数修复；Groth16 整体编译、设备端数值正确性和证明验证仍待实测。

#### DCU-005：写公开输入时，主机函数被检查为调用设备端 `to()`

**1. 问题描述**　`risc0-groth16-sys 0.1.0` 的 `kernels/cuda/ffi.cu:38` 引入 `groth16_prover.cuh`。首错位于 `write_public_file()` 原第 89 行。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_192210.log:593`，第 3685 行为 cc-rs 实际命令。

```text
groth16_prover.cuh:89:7: error: no matching member function for call to 'to'
mont_t.cuh:449:17: note: candidate function not viable: call to __device__ function from __host__ function
```

**3. 原始代码及功能**　`groth16_prover::prove()` 的主机线程从 `witness[1]` 开始取公开输入（现第 289–291 行）。写文件时逐项复制标量，调用 `v.to()` 转入 Montgomery 表示。BLST 的流输出在副本上调用 `from()`，输出带 `0x` 前缀的 64 位十六进制字符串。

**4. 问题分析**　sppark 0.1.12 的 `ff/alt_bn128.hpp:49,86` 根据编译阶段选择 BN254 类型。DTK 的 CUDA 主机阶段使用 BLST；设备阶段定义 `__CUDA_ARCH__`，此时 `fr_t::to()` 来自设备专用的 `mont_t.cuh`。原保护只覆盖流输出，DCC 在设备阶段检查这个主机函数时仍看到了 `v.to()`。提取原函数单独编译也能复现该诊断。

**5. 解决方案**　将已有的 `#ifndef __CUDA_ARCH__` 上移两行，使复制、转换和输出处于同一主机分支。

**6. 改动文件与内容**　`/root/risc0/risc0/groth16-sys/kernels/cuda/groth16_prover.cuh`（RISC0 自有源码，修复随仓库保存）。

```text
-88     fr_t v = public_vars[i];
-89     v.to();
-90 #ifndef __CUDA_ARCH__
+88 #ifndef __CUDA_ARCH__
+89     // 公开输入在主机端转为 Montgomery 表示，供下方输出运算符编码。
+90     fr_t v = public_vars[i];
+91     v.to();
```

**7. 正确性与兼容性**　主机预处理后的三步顺序相同，转换只操作副本。改动限于文件输出循环。NVIDIA CUDA 沿用原有主机分支条件，尚未在 NVIDIA 硬件实测。

**8. 验证过程与结果**　已加载 `/root/dtk_env.sh`。在远程临时目录 `/tmp/risc0-dcu005.Z8RH1M` 从修改前后源码提取同一函数，使用真实的 sppark、BLST 头文件和已有的 `libblst.a`。

- `bash probe.sh before dcu` 复现首错，`bash probe.sh after dcu` 编译成功；DCC 对象也成功链接。修改前后的主机 C++ 版本均编译成功。
- `python3 check_json.py` 对照原版主机、修改后主机和修改后 DCC 三个程序。空数组、单值和 21 个混合值（含 0、跨 limb 值、标量模数减一）输出逐字节相同。全部字符串解码后与输入整数相符，输入缓冲区保持原值。
- `python3 replay.py` 在原 crate 目录重放日志第 3685 行的 `nvcc -c kernels/cuda/ffi.cu` 命令，对象输出指向临时目录。`ffi-after.log` 中原诊断已消失，编译退出 1，下一条为现第 197 行的 `no matching constructor for initialization of 'msm_results'`（原第 196 行）。

**9. 最终状态**　当前编译错误已解决，待功能验证。公开输入序列化已验证，完整 Groth16 证明生成与验证待测。

#### DCU-006：MSM 结果中的 G1/G2 点无法默认构造

**1. 问题描述**　`risc0-groth16-sys 0.1.0` 的 `/root/risc0/risc0/groth16-sys/kernels/cuda/groth16_prover.cuh` 原第 196 行（现第 197 行）在主机端构造 `msm_results`。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_192210.log:606`，第 3685 行为实际编译命令。

```text
groth16_prover.cuh:196:17: error: no matching constructor for initialization of 'msm_results'
groth16_prover.cuh:137:10: note: candidate constructor (the implicit default constructor) not viable: call to __device__ function from __host__ function
```

**3. 原始代码及功能**　`read_fuzzed_results_from_file()` 先声明 `msm_results fuzzed_results;`，再读入 4 个 G1 点和 1 个 G2 点。`prove()` 的局部结果则由 `msm_g1.invoke()` 和 `msm_g2.invoke()` 写入。

**4. 问题分析**　DCC 在设备阶段检查主机代码，默认构造沿 `msm_results → jacobian_t → fp_t / fp2_t → mont_t` 传递。sppark 0.1.12 的三个底层空构造只有设备属性，外层结构的主机默认构造因此不可用。用真实点类型和结果结构单独编译可复现。原日志中同一机制涉及结果、点暂存对象、Pippenger 的桶等 10 条诊断。

**5. 解决方案**　只给三个空构造增加主机调用属性，保留设备属性。调用方仍负责填入有效坐标。

**6. 改动文件与内容**　以下三对文件逐字节一致。两个头文件中的 `inline` 宏原已包含 `__device__`。

| registry 源码 | 仓库路径补丁 |
| --- | --- |
| `/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/sppark-0.1.12/sppark/ff/mont_t.cuh` | `/root/risc0/third_party/sppark/sppark/ff/mont_t.cuh` |
| `/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/sppark-0.1.12/sppark/ff/alt_bn128.hpp` | `/root/risc0/third_party/sppark/sppark/ff/alt_bn128.hpp` |
| `/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/sppark-0.1.12/sppark/ff/alt_bn128-fp2.hpp` | `/root/risc0/third_party/sppark/sppark/ff/alt_bn128-fp2.hpp` |

```text
mont_t.cuh
-205     inline mont_t() {}
+205     // 空构造只预留坐标存储，主机和设备均可调用。
+206     __host__ inline mont_t() {}

alt_bn128.hpp（原第 64 行的 fp_t() 现为第 67 行）
+64 #  ifdef __CUDA_ARCH__
+65     __host__
+66 #  endif
 67     __device__ __forceinline__ fp_t() {}

alt_bn128-fp2.hpp
-45     inline fp2_t()                              {}
+45     __host__ inline fp2_t()                     {}
```

三个发布版原件均在 registry 源文件同目录，后缀为 `.orig`，已与发布包核对。另存的 `mont_t.cuh.pre-DCU-006` 保留了 DCU-004 修复。

**7. 正确性与兼容性**　空构造依旧不赋值。点布局、有限域运算和 G2 的设备表示均沿用原实现。`fp_t()` 的新增属性仅在 `__CUDA_ARCH__` 下生效。NVIDIA 和原生 HIP 尚未实测。

**8. 验证过程与结果**　已加载 `/root/dtk_env.sh`，临时目录为 `/tmp/risc0-dcu006.j6MgRY`。

- 修改前 DCC 探针复现原错。对仓库和 registry 分别执行 `nvcc -arch=native -D__ADX__ -I "$blst" -I "$inc" probe.cu -o check`，其中 `blst` 为 blst-0.3.15 的 `blst/src`，`inc` 为相应的 `sppark` 目录。两份程序在 gfx906 上运行通过。
- 主机端 G1/G2/结果大小为 96/192/576 字节，设备内核回报 96/96/480 字节。`./check fres.bin checked.bin && cmp before-roundtrip.bin checked.bin` 验证 576 字节样本经主机读入、赋值、写回，与修改前主机程序逐字节一致。
- 在临时目录执行 `w="$PWD" python3 replay.py actual` 重放原 `ffi.cu` 编译命令。`actual-ffi.log` 中 10 条原始点构造诊断消失；编译仍退出 1，首错为 `groth16_prover.cuh:383` 的 `fr_t rs = r * s;`。

**9. 最终状态**　当前编译错误已解决，待功能验证。完整 MSM 数值和 Groth16 证明生成与验证仍待测。

#### DCU-007：证明点 C 的主机校正项误用设备端标量乘法

**1. 问题描述**　`risc0-groth16-sys 0.1.0` 的 `groth16_prover::prove()` 计算 `fr_t rs = r * s;` 时失败，原日志指向第 382 行，DCU-006 提交后为第 383 行。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_192210.log:665`，第 3685 行为编译命令。

```text
groth16_prover.cuh:382:17: error: invalid operands to binary expression ('fr_t' and 'fr_t')
mont_t.cuh:402:26: note: candidate function not viable: call to __device__ function from __host__ function
```

**3. 原始代码及功能**　先计算 BN254 标量域乘积 `rs`，再用 `mult(p1, vk.delta_g1, rs)` 计算 G1 点。随后 `cneg(true)` 取负并累加到证明点 C，即 `C ← C − [rs]δ₁`。

**4. 问题分析**　`prove()` 在主机完成这项运算。CUDA 主机阶段使用 BLST 0.3.15 的 Montgomery 乘法；设备阶段 sppark 0.1.12 为 `fr_t` 选择只可由设备调用的 `mont_t::operator*`。DCC 在设备阶段也检查主机函数。原代码在调用 `mult()` 前计算乘积，超出了 `util.cuh:124` 中已有的主机分支。

**5. 解决方案**　将四步校正运算一并限定到主机编译阶段，避免在设备阶段单独保留使用旧 `p1` 的取负和加法。

**6. 改动文件与内容**　`/root/risc0/risc0/groth16-sys/kernels/cuda/groth16_prover.cuh`。原第 383–387 行的计算移至第 385–389 行，新增三行。

```text
+383 #ifndef __CUDA_ARCH__
+384     // 在主机端从证明点 C 减去 [r·s]δ₁，使用 BLST 的标量表示。
 385     fr_t rs = r * s;
 387     mult(p1, vk.delta_g1, rs);
 388     p1.cneg(true);
 389     results.c.add(p1);
+390 #endif
```

**7. 正确性与兼容性**　主机预处理后的探针逐字节相同，保留原有随机标量表示、点乘、负号和加法顺序。该段不启动内核。NVIDIA CUDA 尚未实测。

**8. 验证过程与结果**　加载 `/root/dtk_env.sh` 后，在 `/tmp/risc0-dcu007.c6AAz9` 提取修改前后的源码片段，使用真实 BLST、sppark 和项目的 `mult()`。

- `bash probe.sh before dcu` 复现原错。`bash probe.sh after dcu && ./after-dcu vectors.txt` 分步编译、链接并通过全部 22 组向量；修改前后的主机版本也全部通过。Python 独立解码 Montgomery 标量并以仿射坐标计算期望点，覆盖零、模数减一、无穷远结果及 15 组按项目采样宽度生成的随机值。
- `cmp before-host.ii after-host.ii` 通过。`w="$PWD" python3 replay.py actual` 重放原始 `ffi.cu` 命令，本条标量乘法诊断为 0；编译仍退出 1，首错来自 `groth16_coeffs.cuh:62` 构造 `std::vector<coeff_t>`。

**9. 最终状态**　当前编译错误已解决，待功能验证。点 C 的校正项已通过数值对照；完整证明生成与验证待测。

#### DCU-008：系数预处理中的 `std::vector<coeff_t>` 无法默认构造元素

**1. 问题描述**　`risc0-groth16-sys 0.1.0` 的 `preprocessed_coeffs` 在 `/root/risc0/risc0/groth16-sys/kernels/cuda/groth16_coeffs.cuh:62` 创建主机系数数组，DCC 报构造函数不可用。

**2. 原始错误信息**　`/root/risc0/log/build_20261130_192210.log:770`，第 3685 行为 cc-rs 编译命令。

```text
stl_construct.h:119:25: error: no matching constructor for initialization of 'coeff_t'
groth16_coeffs.cuh:62:26: note: in instantiation of member function 'std::vector<coeff_t>::vector' requested here
```

**3. 原始代码及功能**　`std::vector<coeff_t> coeffs(coeff_count_a + coeff_count_b);` 先创建元素，再把输入记录分到 A/B 两段，建立每组的起始索引并传到设备。每条记录含三个 32 位字段和一个 BN254 标量 `fr_t value`。

**4. 问题分析**　DCC 在设备阶段也检查主机端的 `std::_Construct<coeff_t>`。此时 sppark 0.1.12 选用设备版 `fr_t`，它的空构造仅有 `__device__`，导致 `coeff_t` 的隐式构造不能从主机调用。DCU-006 已给基类 `mont_t()` 补了主机属性。直接编译真实预处理头文件即可复现。

**5. 解决方案**　沿用同文件 `fp_t()` 的条件，只在 `__CUDA_ARCH__` 分支为 `fr_t()` 增加 `__host__`；保留原空函数体和设备属性。

**6. 改动文件与内容**

- registry 源码：`/root/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/sppark-0.1.12/sppark/ff/alt_bn128.hpp`。
- 仓库路径补丁：`/root/risc0/third_party/sppark/sppark/ff/alt_bn128.hpp`。两份已逐字节核对，原第 76 行构造函数移至第 80 行。registry 同目录的 `alt_bn128.hpp.orig` 已与发布包核对；`alt_bn128.hpp.pre-DCU-008` 保留本轮修改前含 DCU-006 的版本。

```text
+76 #  ifdef __CUDA_ARCH__
+77     // 主机端构造系数数组时也需要 fr_t 的空构造。
+78     __host__
+79 #  endif
 80     __device__ __forceinline__ fr_t() {}
```

**7. 正确性与兼容性**　调用属性不改变标量初始化、Montgomery 表示或记录布局。设备端仍可默认构造 `coeff_t`；CUDA 主机阶段仍使用 BLST，纯 HIP 分支沿用原条件。NVIDIA 和原生 HIP 尚未实测。

**8. 验证过程与结果**　加载 `/root/dtk_env.sh` 后，在 `/tmp/risc0-dcu008.bW5U7N` 运行 `bash probe.sh "$tag" "$inc"`（`inc` 为对应副本的 `sppark` 目录）。修改前复现原错。修改后以 `repo`、`registry` 为标记分别编译、链接，均在 gfx906 通过以下检查。

```bash
./"$tag" "$tag.bin" "$tag-reload.bin" "$tag-device.bin"
python3 verify.py "$tag"
```

- 9 条交错输入按原代码预处理；写盘、读回、再写盘逐字节相同。设备内核读到的三个字段和每条标量的 32 字节均匹配独立参考。A/B 索引分别为 `[0,2,3,4,5]` 和 `[0,1,3,4]`。两端记录大小均为 48 字节，标量偏移均为 16。
- `w="$PWD" python3 replay.py actual` 重放原 `ffi.cu` 编译命令。`actual-ffi.log` 中原诊断为 0；编译仍退出 1，新首错为 `pippenger.cuh:508:17: error: no matching function for call to 'batch_addition'`。

**9. 最终状态**　当前编译错误已解决，待功能验证。系数预处理和设备读回已验证，端到端证明待测。

## 第四部分　当前移植进度与遗留问题

sppark 的 CUDA 编译和设备枚举已通过。cust_raw 已链接 DTK 驱动库并枚举到 1 张 DCU。ZKP、RV32IM、recursion、Keccak、Groth16 的完整编译、r0vm 最终链接、Zeth 集成及证明生成与 receipt 验证仍待实测。下一轮从操作者提供的新错误继续。

DCU-003 的协议生成和单包构建已通过。日志第 453 行起另有并行 CUDA 编译任务的诊断，留待操作者重新整体编译后按首错处理。

DCU-004 的 Montgomery 默认参数和 DCU-005 的公开输入序列化均已通过局部验证。其后的 MSM 结果默认构造已按 DCU-006 修复。

以 `build_20261130_192210.log` 为基准，按文件、行号和诊断文本去重，共 19 条源码诊断，按操作归为 6 组。已修 4 组、13 条：公开输入 `to()`（1 条）、MSM 点类型默认构造（10 条）、点 C 校正项的 `fr_t` 乘法（1 条）、`coeff_t` 默认构造（1 条）。待修 2 组、6 条：MSM 内核启动调用（2 条，当前首错为 `pippenger.cuh:508` 的 `batch_addition`）、点运算中的域操作（4 条）。原日志触及编译器报错上限，局部重放后同组可出现更多位置。
