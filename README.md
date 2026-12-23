# FuckClassroom 本地语音转写插件

FuckClassroom 的独立本地语音转写插件，插件 ID 为 `transcription`。

## 功能

- faster-whisper 本地语音转写
- CUDA / CPU 运行环境检测与回退。打开宿主的开发者诊断后可查看运行库版本和支持精度。
- 模型下载、删除、缓存状态与下载进度
- 简体中文转换
- 独立 Worker 进程执行长时间转写任务

## 模型推荐与别名

模型下拉列表优先展示适用于中文课堂的 `large-v3-turbo`（速度与质量均衡）、`large-v3`（精度优先）、`medium`（资源折中），并提示小模型和仅英语模型的局限。推荐属于定性指引，不代表在所有录音上的精度排名。

模型选择按 faster-whisper 的 Hugging Face 仓库 ID 去重，例如 `turbo` 和 `large-v3-turbo` 只展示 `large-v3-turbo`，`large` 和 `large-v3` 只展示 `large-v3`。**历史设置中的别名仍然兼容**，打开设置会显示标准名称；不会重复下载同一仓库。

## 依赖

- FuckClassroom: `>=0.3.0.dev0`
- Plugin API: `1`
- Required plugin: `processing`
- `faster-whisper>=1.1`
- `huggingface-hub>=0.32`
- `opencc-python-reimplemented>=0.1.7`

Worker 通过插件包内的 `.engine` 加载实现，不依赖主仓的 `fuckclassroom.plugins.transcription` 包。

## 开发

分块转写的解码线程只检查本地停止标记，进度和取消请求由任务线程统一处理。分块解码失败或用户取消时，先通知其他解码线程退出，再结束当前处理。打开录像的超时为 10 秒，媒体读取和跳转请求的超时为 15 秒。网络超时直接上报失败，避免再次进入没有超时限制的整段读取；其他分块兼容问题仍保留整段流式解码回退。

回归测试覆盖并行预取退出、解码超时、取消和出错回退；卡住的媒体连接使用本地 HTTP 服务和真实 PyAV 验证：

```sh
python -m pip install av numpy
python -m unittest discover -s tests -v
```

开发分支为 `plugin-management`。合并到 `main` 后，CI 成功会自动发布 Registry v1 beta Release。
