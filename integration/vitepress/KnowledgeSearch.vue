<script setup>
import { ref, watch } from 'vue'

/**
 * KnowledgeSearch —— 知识引擎搜索框（VitePress 全局组件）
 *
 * 数据来自 knowledge-engine 的 FastAPI：
 *   GET /search?q=...&k=8&mode=hybrid
 * 返回结果自带引用跳转（豆包库 → 手机站 #/doc/<id>；Obsidian → obsidian://；
 * 本地文件 → file:///）。见 knowledge-engine/integration/vitepress/README.md。
 */
const API_BASE = 'http://127.0.0.1:8787'

const query = ref('')
const results = ref([])
const loading = ref(false)
const error = ref('')
const searched = ref('')
const elapsed = ref(0)

const SOURCE_LABEL = {
  doubao: '豆包库',
  obsidian: 'Obsidian',
  resources: '资源库',
  internship: '找实习',
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g,
    c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]))
}

/** 给命中片段做关键词高亮（与内置 /ui 页面同款逻辑）。 */
function hlSnippet(hit) {
  let html = esc(hit.snippet)
  const terms = [...new Set((hit.query || '').split(/\s+/).filter(t => t.length > 1))]
  for (const t of terms) {
    try {
      html = html.replace(new RegExp(esc(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi'),
        m => `<mark>${m}</mark>`)
    } catch { /* 正则转义失败就原样展示 */ }
  }
  return html
}

let timer = null
watch(query, (v) => {
  clearTimeout(timer)
  if (!v.trim()) { results.value = []; searched.value = ''; return }
  timer = setTimeout(() => doSearch(v.trim()), 300)
})

async function doSearch(q) {
  loading.value = true
  error.value = ''
  try {
    const res = await fetch(`${API_BASE}/search?q=${encodeURIComponent(q)}&k=8&mode=hybrid`)
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const body = await res.json()
    results.value = body.results.map(r => ({ ...r, query: q }))
    searched.value = q
    elapsed.value = body.latency_ms
  } catch (e) {
    error.value = '搜索引擎未启动（先运行 ke serve），或接口地址不对'
    results.value = []
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="ke-search">
    <input
      v-model="query"
      class="ke-input"
      type="search"
      placeholder="搜索全库：豆包 634 篇 + Obsidian + 资源库 + 找实习…"
      spellcheck="false"
    />
    <p v-if="loading" class="ke-hint">检索中…</p>
    <p v-else-if="error" class="ke-error">{{ error }}</p>
    <p v-else-if="searched && !results.length" class="ke-hint">没有找到与「{{ searched }}」相关的内容</p>
    <p v-else-if="searched" class="ke-hint">
      「{{ searched }}」共 {{ results.length }} 条命中 · 混合检索 {{ elapsed }} ms
    </p>

    <ol v-if="results.length" class="ke-list">
      <li v-for="(r, i) in results" :key="r.chunk_id" class="ke-item">
        <span class="ke-rank">{{ i + 1 }}</span>
        <div class="ke-body">
          <a class="ke-title" :href="r.url || r.path" target="_blank" rel="noopener">
            {{ r.doc_title }}
          </a>
          <p class="ke-meta">
            <span class="ke-badge">{{ SOURCE_LABEL[r.source] || r.source }}</span>
            <span class="ke-cat">{{ r.category }}</span>
            <span class="ke-score">score {{ r.score }}</span>
            <span class="ke-channels">{{ r.channels.join(' + ') }}</span>
          </p>
          <p class="ke-snippet" v-html="hlSnippet(r)"></p>
        </div>
      </li>
    </ol>
  </div>
</template>

<style scoped>
.ke-search { margin: 1rem 0; }
.ke-input {
  width: 100%; box-sizing: border-box; padding: .6rem .9rem;
  border: 1px solid var(--vp-c-divider); border-radius: 8px;
  font-size: 1rem; background: var(--vp-c-bg);
}
.ke-input:focus { outline: none; border-color: var(--vp-c-brand-1); }
.ke-hint { margin: .6rem 0 0; font-size: .85rem; color: var(--vp-c-text-3); }
.ke-error { margin: .6rem 0 0; font-size: .85rem; color: var(--vp-c-danger-1); }
.ke-list { list-style: none; margin: .8rem 0 0; padding: 0; }
.ke-item { display: flex; gap: .7rem; padding: .65rem 0; border-bottom: 1px dashed var(--vp-c-divider); }
.ke-rank { color: var(--vp-c-text-3); font-variant-numeric: tabular-nums; }
.ke-title { font-weight: 600; color: var(--vp-c-brand-1); text-decoration: none; }
.ke-title:hover { text-decoration: underline; }
.ke-meta { margin: .2rem 0; font-size: .78rem; color: var(--vp-c-text-3); display: flex; gap: .6rem; flex-wrap: wrap; }
.ke-badge { background: var(--vp-c-brand-soft); color: var(--vp-c-brand-1); border-radius: 4px; padding: 0 .4rem; }
.ke-snippet { margin: .2rem 0 0; font-size: .86rem; color: var(--vp-c-text-2); }
</style>
