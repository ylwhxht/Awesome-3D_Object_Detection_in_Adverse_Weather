# 网页改版与维护

本项目为 IEEE TPAMI 已录用综述的配套网站。网站从 `README.md` 生成文献库，无需安装第三方运行依赖。

## 已实现

- 浅色学术风格、可记忆的深色模式、桌面与移动端布局。
- 正文、导航、研究卡片与文献卡片字号增大；Research Map 和 Field Notes 前置，The Reading Room 位于最后一个主内容区。
- [综述视频](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/#video) 长 2 分 18 秒，提供七个章节入口。点击 Watch video、播放器或章节时才开始播放。替换视频时请核对封面、片长和各章节的起始秒数。
- 首页按晴 → 雾 → 雨 → 雪自动循环，每种天气停留 8 秒；天气标签、进度条、相机短片和点云粒子同步切换。
- 右上角播放真实数据集相机短片：晴、雨、雪来自 Boreas，雾来自 RADIATE。四段静音循环视频合计约 1.4 MB；提供来源、序列与授权说明，加载失败时保留对应天气的实拍首帧和来源链接。
- 点云示意保留持续移动的道路、扫描光带、雷达转动、目标体积重建和鼠标视差。
- 统一按钮暂停／恢复天气轮播、相机短片和点云动画，并记住播放状态。首次访问遵循系统减少动画设置；系统设置变化时重新遵循系统偏好。页面不可见或画面离开视口时停止播放，以限制资源消耗。
- 截至 2026 年 12 月 28 日，文献库有 251 个去重条目、279 条分类记录和 378 个不同的资源链接。
- [New](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/?view=latest#library) 视图展示最近一批新增条目，支持叠加搜索、方向、年份和资源筛选。
- 10 个研究方向，标题／别名／方向／期刊会议搜索，年份与资源类型组合筛选，排序与渐进加载。
- 浏览器本地阅读清单、Markdown 导出、筛选链接分享、前进后退状态恢复。
- 可点击研究地图与键盘可操作的传感器标签页，移动端折叠菜单。
- 本地字体，避免页面依赖外部字体服务；图片延迟加载。原 23.8 MB 动图不再作为页面依赖。
- 键盘 `/` 聚焦搜索、Esc 清空搜索、跳过导航、可见焦点、动态结果播报和空结果提示。

## GitHub Pages 使用方式

GitHub Pages 从 `main` 分支的仓库根目录发布，项目主页为 <https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/>。站内静态资源使用相对路径。原 TPAMI 长地址由个人 Pages 仓库中的[跳转页](https://github.com/ylwhxht/ylwhxht.github.io/blob/master/TPAMI.Survey-3D-Object-Detection-for-Autonomous-Driving-under-Adverse-Weather-Conditions/index.html)转发。启用 JavaScript 时会保留查询参数和页面锚点。

发布所需文件为 `index.html`、`styles.css`、`app.js`、`scene.js`、`data.js`、`favicon.svg`、`.nojekyll`、`fonts/`、`images/kradar_examples.png`、`images/survey-overview.mp4` 及同名 JPG 封面、四组 `images/camera-*.mp4`／`.jpg` 和 `images/CAMERA-SOURCES.md`。`dist/` 是相同页面的打包输出，供其他静态托管平台使用。

改版以提交 `8086a29b4a17bffc0669f821d21ac4a51bd8ac57` 为基线，保留原始文献清单和图片。后续提交到 `main` 后，由 GitHub Pages 发布流程更新主页。

## 更新文献

1. 维护 `README.md` 的论文、年份、分类、链接和更新日志。新增论文在标题行的 `<br>` 后标记日期，例如 `<!-- added:2026.12.28 -->`，与更新日志中的 `* [2026.12.28]` 一致。同一论文在不同方向的标记必须相同。仅修订已有论文时保留其原有标记。
2. 执行 `node scripts/build.mjs`，重新生成 `data.js`、`index.html` 中的资源版本标识和 `dist/`。
3. 执行 `node --check app.js`、`node --check scene.js`、`node scripts/check.mjs`。
4. 同步更新概览数字、调研说明和 `index.html` 中的调研说明链接。提交更新后的静态文件，包括 `index.html` 和 `data.js`。资源版本随内容变化，避免浏览器继续使用上一版脚本、样式或文献数据。

解析器只合并标题、年份和主要来源链接相同的记录，并保留所有分类与补充链接；不同版本和来源中不同标题仍然独立保留。修改论文题名、年份或主链接前，先从 `data.js` 查出原有的 12 位 ID。在该论文每个标题行末尾保留相同的 ID，例如 `<!-- id:e74eca49de84 -->`，以便原有阅读清单继续识别该论文。

补充的 arXiv 和项目链接按原清单保留；标为 `project (code pending)` 的链接不会计入“已有代码”筛选和统计。年份筛选采用出版说明中的最后一个四位年份，缺失时采用分组年份。若文章尚未到正式卷期，先写卷期，再写本次用于分组的公开记录年份。

本次文献筛选范围、来源和核查方法见[更新说明](RESEARCH_UPDATE_2026-12-28.md)。点云画面是交互示意图，相机窗口是真实数据集画面；两者只对应天气类别，不代表同步传感器测量或实际检测输出。

## 本地预览

需要 Node.js。先执行 `node scripts/build.mjs`，再执行 `node scripts/serve.mjs`，打开 `http://127.0.0.1:4173`。

## 素材来源

- 文献与研究分类：本仓库的 [README](README.md#table-of-contents)。
- 天气样例图片：原仓库中的 K-Radar 图片，网页保留 K-Radar 来源链接。
- 相机短片：Boreas（CC BY 4.0）与 RADIATE（CC BY-NC-SA 4.0）。序列、原始下载链接、作者、处理方式和授权见 [CAMERA-SOURCES.md](images/CAMERA-SOURCES.md)。
- 字体：Google Fonts 的 DM Sans 与 Instrument Serif，授权文件在 `fonts/`。
- 点云示意、界面图标与交互为本次制作的 Canvas、SVG 和原生 JavaScript。

阅读清单保存在当前浏览器，换设备或清除浏览器存储不会同步；可随时导出 Markdown 留存。分享筛选视图使用 URL 参数，阅读清单通过导出文件分享。
