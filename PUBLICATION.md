# 发布与维护

## 发布版本

接入修订候选为`provoke-publication-20261105-resources`，保存在`release/resource-setup-20261105`分支；完整本地资源重建的最终核验尚待完成，暂未建立该正式标签。临床实现仍冻结于`provoke-publication-20261105`，全部旧标签保留。接入修订仅加入公开资源元数据、固定上游模型准备、本地PDF/索引/配置构建及计数服务部署说明与检查，不改变临床定义、提示、工具契约、公式、额度或恢复政策。遗传条件解释错误仍为已知局限，不记作接入修订成果。

## GitHub内容

发布本仓库Git跟踪的源码、实际提示与接口、配置模板、依赖身份、必要合成测试、示例和文档。不要上传仓库父目录。

仓外保存密钥、私有端点和配置、医学原文/索引/权重、研究题库、实际回答、评分、统计、日志和数据库。`.gitignore`提供常见排除项；发布前仍应查看`git status`与`git ls-files`。

## 许可与归属

项目原创源码及团队原创的冻结计算器实现采用Apache-2.0。许可证见`LICENSE`，版权及来源说明见`NOTICE`。医学文献、模型权重和单独安装的依赖遵守各自条款，不因本仓采用Apache-2.0而改变。

## 核对与复现

使用README中的安装、完整性检查、离线测试、环境检查及单轮运行入口。仓外资源的格式和身份要求见`resources/README.md`。环境检查不发送模型、计数或检索请求，也不验证服务可达性。

首次接入按`docs/GETTING_STARTED.md`；27份医学原文及含原文索引没有明确再分发授权，按`resources/SOURCES.md`合法获取并本地构建。公开元数据和页文字指纹不能替代原文。模型下载按固定上游版本及许可，计数服务按`docs/COUNTING_SERVICE.md`独立部署。`dependencies.local.json`明确记录本地构建，不改写原`runtime/dependencies.json`，不把重建文件称为原研究字节快照。

模型正文、程序结果区、实际交付和阅读呈现的字段含义见`docs/OUTPUTS.md`。默认生成的七维空白评分页与当前论文四项评价的关系见`docs/EVALUATION.md`。研究材料来源、评分、评审者分配和统计方案应在对应研究协议中明确记录。

## 版本维护

后续修改使用Git提交与新标签，保留原冻结标签。发布前运行`python -B tools/check_release.py`、`python -B tests/run_offline.py`和`node tests/test_review_ui.cjs`。如修改发布文件，应更新`RELEASE.json`文件哈希并建立新版本。旧首次输出与失败记录保留在原运行位置。
