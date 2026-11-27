import type { Variants } from "motion/react"
import { motion } from "motion/react"
import { useTranslation } from "react-i18next"

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { AdvancedPanel } from "./advanced-panel"
import { GenerateBar } from "./generate-bar"
import { PresetChips } from "./preset-chips"
import { PromptEditor } from "./prompt-editor"
import { RefUploader } from "./ref-uploader"
import { SeedField } from "./seed-field"
import { SizeFields } from "./size-fields"
import { StepsField } from "./steps-field"
import { useFormIssues } from "./use-generate-form"

/** Slight stagger on tab entry; MotionConfig reducedMotion="user" governs. */
const stack: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.05 } },
}

const section: Variants = {
  hidden: { opacity: 0, y: 8 },
  show: { opacity: 1, y: 0, transition: { duration: 0.25, ease: "easeOut" } },
}

/**
 * The generation form: presets → references → prompt → size/steps → seed →
 * advanced → submit. Validation runs once here and fans out to the fields.
 */
export function PlaygroundForm() {
  const { t } = useTranslation("playground")
  const issues = useFormIssues()

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("formTitle")}</CardTitle>
        <CardDescription>{t("formDescription")}</CardDescription>
      </CardHeader>
      <CardContent>
        <motion.div
          variants={stack}
          initial="hidden"
          animate="show"
          className="flex flex-col gap-6"
        >
          <motion.section variants={section}>
            <PresetChips />
          </motion.section>

          <motion.section variants={section}>
            <RefUploader issue={issues.refs} />
          </motion.section>

          <motion.section variants={section}>
            <PromptEditor issue={issues.prompt} />
          </motion.section>

          <motion.section
            variants={section}
            className="grid gap-6 md:grid-cols-2"
          >
            <SizeFields issues={issues} />
            <StepsField issue={issues.steps} />
          </motion.section>

          <motion.section variants={section}>
            <SeedField issue={issues.seed} />
          </motion.section>

          <motion.section variants={section}>
            <AdvancedPanel cfgIssue={issues.cfg} negativeIssue={issues.negative} />
          </motion.section>

          <motion.section variants={section}>
            <GenerateBar issues={issues} />
          </motion.section>
        </motion.div>
      </CardContent>
    </Card>
  )
}
