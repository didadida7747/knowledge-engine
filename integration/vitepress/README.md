# VitePress 接入指南

把知识引擎接进 `_知识站构建（VitePress）`，两种模式按需选：

## 模式 A：API 实时搜索（推荐，完整能力）

`KnowledgeSearch.vue` 已放在本目录。接入三步：

**1. 拷组件**

```
cp integration/vitepress/KnowledgeSearch.vue  \
   "E:/02-项目/ai资料(豆包)/_知识站构建（VitePress）/components/"
```

**2. 注册组件** —— 知识站的 `.vitepress/theme/index.ts` 是
`Layout: MyLayout.vue` 结构，在其基础上加一行 `enhanceApp`：

```ts
import DefaultTheme from 'vitepress/theme'
import MyLayout from './MyLayout.vue'
import KnowledgeSearch from '../../components/KnowledgeSearch.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout: MyLayout,
  enhanceApp({ app }) {
    app.component('KnowledgeSearch', KnowledgeSearch)
  },
}
```

也可以不走全局注册：在 `MyLayout.vue` 里直接
`import KnowledgeSearch from '../../components/KnowledgeSearch.vue'`
并放进首页槽位（想固定在导航下方时用这种）。

**3. 用在任意 md 页面**（如 `home.md` 顶部）：

```md
<KnowledgeSearch />
```

组件行为：输入防抖 300ms → 调 `GET http://127.0.0.1:8787/search?mode=hybrid` →
渲染命中片段 + 来源徽标 + 引用跳转链接。跨域已在 FastAPI 侧放开 CORS。

> 想改 API 地址，编辑组件里的 `API_BASE` 常量。

## 模式 B：静态索引（离线兜底，无后端依赖）

每周更新流水线会自动把 `public/knowledge-index.json` 同步到 VitePress 的
`public/`（见 `scripts/weekly_update.ps1` 第 4 步）。这个 JSON 包含全库
doc_id / 标题 / 分类 / 跳转链接 / 摘录，可配合 fuse.js 做客户端轻量检索：

```js
import Fuse from 'fuse.js'
const idx = await fetch('/knowledge-index.json').then(r => r.json())
const fuse = new Fuse(idx.docs, { keys: ['title', 'excerpt'], threshold: 0.35 })
```

注意：静态模式只有文档级匹配，没有 BM25/向量混合与片段级打分；
正式体验请用模式 A（README 的说法：静态是降级方案，API 是主路径）。

## 引用跳转规则

| 来源 | 链接形态 |
|---|---|
| 豆包库 | `KE_DOUBAO_SITE_URL#/doc/<id>`（手机站 hash 路由） |
| Obsidian | `obsidian://open?vault=<库名>&file=<相对路径>`（点开直达笔记） |
| 资源库 / 找实习 | `file:///` 绝对路径（资源管理器打开） |
