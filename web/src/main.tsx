import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import App from "./App"
import { initI18n } from "./i18n"
import { readStoredLang } from "./stores/ui-store"
import "./index.css"

// i18n initializes before the first render, seeded from the persisted
// language (`kokorin.lang`, default en).
initI18n(readStoredLang())

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
