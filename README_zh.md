# GeoAlign-WAM

基于几何对齐的世界动作模型。本仓库由迁移后的 Point4D-WAM / FastWAM_alignc 研究代码整理而来。

模型以指令、机器人状态以及 RGB / 基座坐标系 pointmap 为输入，联合学习未来外观、几何与动作。对齐头从预测的干净 4D 潜变量预测动作流目标；S1 对几何潜变量停止梯度，S2 允许对齐梯度回传到世界模型。

安装、训练和评测命令见 [英文 README](README.md)。数据规范见 [DATA.md](docs/DATA.md)，源代码出处与本次修改见 [SOURCE_LINEAGE.md](docs/SOURCE_LINEAGE.md)。保留 `fastwam` 内部包名以兼容历史 checkpoint。

当前发布代码和主页；论文、作者名单、权重及处理后数据尚未发布。本次整理完成的检查范围见 [RELEASE_STATUS.md](docs/RELEASE_STATUS.md)，不将源码检查表述为全模型 GPU 复现。网页演示是选取的仿真成功案例。
