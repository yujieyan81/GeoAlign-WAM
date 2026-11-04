# GeoAlign-WAM

**Geometry-aligned World-Action Modeling**：面向机器人操作的几何对齐世界动作模型。

模型以指令、机器人状态以及 RGB / 基座坐标系 pointmap 为输入，联合学习未来外观、几何与动作。对齐头从预测的干净 4D 潜变量预测动作流目标；S1 对几何潜变量停止梯度，S2 允许对齐梯度回传到世界模型。

安装、训练和评测命令见 [英文 README](README.md)。Python 包名为 `geoalign_wam`，主模型类为 `GeoAlignWAM`。数据规范见 [DATA.md](docs/DATA.md)，升级说明见 [NAMESPACE_MIGRATION.md](docs/NAMESPACE_MIGRATION.md)。历史 v1 张量 checkpoint 继续可读，新保存的适配器使用本项目的格式标识。

当前代码仓库和网页预览均保持私有；论文、作者名单、权重及处理后数据尚未发布。检查范围见 [RELEASE_STATUS.md](docs/RELEASE_STATUS.md)，源码检查不等同于全模型 GPU 复现。网页包含选取的真机及仿真演示，不代表整体成功率。

原始许可证、第三方署名和来源记录分别保留在 [LICENSE](LICENSE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [SOURCE_LINEAGE.md](docs/SOURCE_LINEAGE.md)。
