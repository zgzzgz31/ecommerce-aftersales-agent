# 小阳智能客服前端使用说明

## 快速开始

### 方式 1：独立 HTML 文件

1. 双击 `chat.html` 在浏览器中打开
2. 确保后端服务运行在 `http://localhost:8000`
3. 开始对话

### 方式 2：FastAPI 托管（推荐）

1. 启动后端服务：`python main.py`
2. 访问：`http://localhost:8000/static/chat.html`
3. 无跨域问题，直接使用

## 自定义配置

打开 `chat.html`，修改顶部配置区：

```javascript
const CONFIG = {
    // 主题：'warm'（暖阳橙） | 'cool'（清爽蓝） | 'cute'（粉萌系）
    theme: 'warm',
    
    // 自定义主色（覆盖主题色）
    primaryColor: '#FF5722',  // 示例：改为深橙色
    
    // 客服信息
    botName: '小阳',      // 修改客服名称
    botAvatar: '🌟',     // 修改头像 Emoji
    
    // API 地址（通常无需修改）
    apiBase: null,  // null = 自动检测
    
    // 功能开关
    showSessionId: true,        // 是否显示会话 ID
    enableMarkdown: true        // 是否启用 Markdown 渲染
};
```

## 主题预览

**Warm（暖阳橙）- 默认**
- 主色：#FF9800
- 风格：温暖治愈，适合电商客服

**Cool（清爽蓝）**
- 主色：#2196F3
- 风格：现代专业，适合科技类

**Cute（粉萌系）**
- 主色：#FF4081
- 风格：活泼可爱，适合年轻用户

## 功能说明

- **多轮对话**：自动保持上下文，支持连续追问
- **流式输出**：AI 回复逐字显示，体验流畅
- **会话管理**：可清空对话重新开始
- **响应式设计**：自动适配桌面和手机
- **快捷键**：Enter 发送，Shift+Enter 换行

## 浏览器兼容性

- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

## 常见问题

**Q: 发送消息后没有回复？**
A: 检查后端服务是否运行，API key 是否配置正确。

**Q: 提示"连接失败"？**
A: 确保后端在 `http://localhost:8000` 运行，或修改 `CONFIG.apiBase`。

**Q: 如何更换主题？**
A: 修改 `CONFIG.theme` 为 'warm'、'cool' 或 'cute'。

**Q: 如何自定义颜色？**
A: 设置 `CONFIG.primaryColor` 为任意 HEX 颜色值。
