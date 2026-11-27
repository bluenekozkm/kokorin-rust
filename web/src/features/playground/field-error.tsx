import { useTranslation } from "react-i18next"

import type { FieldIssue } from "./validation"

interface FieldErrorProps {
  issue: FieldIssue
  /** id for the field's aria-describedby wiring. */
  id: string
}

/**
 * Renders one field-level validation issue as its i18n message. The switch is
 * deliberately explicit (no dynamic key building) so every key stays type
 * checked against the resource dictionary.
 */
export function FieldError({ issue, id }: FieldErrorProps) {
  const { t } = useTranslation(["playground", "common"])
  const params = issue.params ?? {}

  let message: string
  switch (`${issue.field}:${issue.code}`) {
    case "prompt:required":
      message = t("playground:err.promptRequired")
      break
    case "prompt:tooLong":
      message = t("playground:err.promptTooLong", params)
      break
    case "refs:tooMany":
      message = t("playground:err.refsTooMany", params)
      break
    case "width:range":
      message = t("playground:err.widthRange", params)
      break
    case "width:multiple":
      message = t("playground:err.widthMultiple", params)
      break
    case "height:range":
      message = t("playground:err.heightRange", params)
      break
    case "height:multiple":
      message = t("playground:err.heightMultiple", params)
      break
    case "steps:integer":
      message = t("playground:err.stepsInteger")
      break
    case "steps:range":
      message = t("playground:err.stepsRange", params)
      break
    case "seed:integer":
      message = t("playground:err.seedInteger")
      break
    case "seed:range":
      message = t("playground:err.seedRange", params)
      break
    case "cfg:range":
      message = t("playground:err.cfgRange", params)
      break
    case "negative:required":
      message = t("playground:err.negativeRequired")
      break
    case "previewEvery:integer":
      message = t("playground:err.previewEveryInteger")
      break
    case "previewEvery:range":
      message = t("playground:err.previewEveryRange", params)
      break
    default:
      message = t("common:unexpectedError")
  }

  return (
    <p id={id} role="alert" className="text-xs font-medium text-destructive">
      {message}
    </p>
  )
}
