import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { AnimatePresence, MotionConfig, motion } from "motion/react"
import { useTranslation } from "react-i18next"

import { Header } from "@/components/header"
import { ThemeProvider } from "@/components/theme-provider"
import { Toaster } from "@/components/ui/sonner"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { TooltipProvider } from "@/components/ui/tooltip"
import { useI18nSync } from "@/hooks/use-i18n-sync"
import { useUiStore, type TabId } from "@/stores/ui-store"
import { LibraryView } from "@/views/library-view"
import { PlaygroundView } from "@/views/playground-view"

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
})

export default function App() {
  const { t } = useTranslation("common")
  useI18nSync()
  const activeTab = useUiStore((state) => state.activeTab)
  const setActiveTab = useUiStore((state) => state.setActiveTab)

  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <MotionConfig reducedMotion="user">
          <TooltipProvider delayDuration={200}>
            <div className="mx-auto flex min-h-dvh w-full max-w-6xl flex-col px-4 sm:px-6">
              <Header />
              <main className="flex-1 py-6">
                <Tabs
                  value={activeTab}
                  onValueChange={(value) => setActiveTab(value as TabId)}
                >
                  <TabsList>
                    <TabsTrigger value="playground">
                      {t("tabPlayground")}
                    </TabsTrigger>
                    <TabsTrigger value="library">
                      {t("tabLibrary")}
                    </TabsTrigger>
                  </TabsList>
                  <AnimatePresence mode="wait" initial={false}>
                    <motion.div
                      key={activeTab}
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -10 }}
                      transition={{ duration: 0.18, ease: "easeOut" }}
                      className="pt-4"
                    >
                      {activeTab === "playground" ? (
                        <PlaygroundView />
                      ) : (
                        <LibraryView />
                      )}
                    </motion.div>
                  </AnimatePresence>
                </Tabs>
              </main>
              <footer className="border-t py-4 text-center text-xs text-muted-foreground">
                {t("footer")}
              </footer>
            </div>
            <Toaster position="bottom-right" />
          </TooltipProvider>
        </MotionConfig>
      </ThemeProvider>
    </QueryClientProvider>
  )
}
