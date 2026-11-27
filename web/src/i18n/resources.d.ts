import type { Dict } from "./en"

/**
 * Teaches react-i18next the resource shape so `t()` calls are fully typed
 * (keys and interpolation) — no `any` anywhere in the i18n layer.
 */
declare module "i18next" {
  interface CustomTypeOptions {
    defaultNS: "common"
    resources: {
      common: Dict["common"]
      playground: Dict["playground"]
      job: Dict["job"]
      library: Dict["library"]
    }
  }
}
