# `pi-tool-only-io`

适用于 `@earendil-works/pi` 的扩展插件：让你能够**更自由地编排提示词**，并**把工具调用充分利用起来**（仅调整结构，不改动任何提示词内容）。

## 部署方法

### 方式 1：GitHub 一键安装（推荐）

```bash
pi install git:github.com/kitsch258/pi-tool-only-io
```

* 更新：`pi update --extensions`
* 卸载：`pi remove git:github.com/kitsch258/pi-tool-only-io`
* 单次临时加载：`pi -e git:github.com/kitsch258/pi-tool-only-io`

### 方式 2：本地目录部署

1. 将插件文件夹放入扩展目录：
   * macOS / Linux：`~/.pi/agent/extensions/pi-tool-only-io`
   * Windows：`%USERPROFILE%\.pi\agent\extensions\pi-tool-only-io`
2. 进入目录安装依赖：
   ```bash
   cd ~/.pi/agent/extensions/pi-tool-only-io
   npm install
   ```
3. 启动 `pi`（若已在运行中，输入 `/reload` 即可生效）。

## 基本开关

* **界面按钮**：全屏模式下点击输入框上方的切换按钮
* **快捷键**：`Alt+P`
* **命令**：`/png`（或 `/png on`、`/png off`、`/png status`）

## 许可证

采用 [PolyForm Noncommercial License 1.0.0](./LICENSE) 授权，仅供个人学习交流与非商业用途，禁止任何未经授权的商业化使用。
