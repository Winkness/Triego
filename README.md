# TriEgo 论文项目网页

纯静态网页，无需 npm、编译或后端。基于 Nerfies 模板，当前仅填入 PDF 中的完整英文题目和摘要（清理 PDF 换行与断词，保留原文内容和指标）。作者、机构、论文下载、代码、数据集和引用信息暂未添加。

## 本地查看

直接用浏览器打开 `index.html` 即可。也可以在此目录执行 `python -m http.server 8000`（需要安装 Python），然后访问 `http://localhost:8000`。

## 补充图片和视频

编辑 `static/js/index.js` 顶部的 `MEDIA`：

```js
const MEDIA = {
  imageSrc: './static/images/triego-overview.png',
  imageAlt: 'TriEgo framework overview',
  videoSrc: './static/videos/triego-demo.mp4',
  videoPoster: ''
};
```

- 图片放在 `static/images/`；视频可新建 `static/videos/` 目录后放入。
- 空字符串表示暂未提供，会显示 coming soon 占位区域，不请求任何旧演示素材。
- `videoSrc` 接受浏览器支持的 MP4/WebM 文件路径或 HTTPS 直链；YouTube/Bilibili 播放页面链接不能直接填入，需要之后改为 iframe 嵌入。
- 顶部 Image / Video 按钮会跳转到相应区域。素材加载失败时显示不可用提示。
- 所有本地路径保持 `./static/...` 形式，兼容 GitHub Pages 的项目子路径。

## 发布到 GitHub Pages

1. 在 GitHub 创建一个公开仓库，例如 `triego`。
2. 上传**当前文件夹内的内容**到仓库根目录：根目录直接包含 `index.html`、`static/`、`.nojekyll` 和 `README.md`。不要把外层 `nerfies.github.io-main` 文件夹整体作为仓库内的一级目录。原始 PDF 不属于当前网页发布文件。
3. 打开仓库 **Settings → Pages**。
4. 在 **Build and deployment → Source** 选择 **Deploy from a branch**。
5. 在 **Branch** 选择 `main` 和 `/(root)`，点击 **Save**。
6. 等待部署完成，在 Pages 页面查看网站地址。仓库名为 `triego` 时，通常是 `https://你的用户名.github.io/triego/`。以 Pages 显示的实际地址为准。
7. 后续修改后提交到同一分支即可触发更新；部署进度可查看仓库 Actions。

官方说明：https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site

只发布当前目录即可。原模板未使用的图片、视频、插值帧、轮播/滑块脚本及样式已清理；static/images/ 和 static/videos/ 保留为空目录，供后续放入 TriEgo 素材。本次没有执行线上发布。

## 模板许可

模板来自 [Nerfies](https://nerfies.github.io/) 及其 [源代码](https://github.com/nerfies/nerfies.github.io)，遵循 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。页脚保留来源和许可链接；论文内容的权利归作者所有。
