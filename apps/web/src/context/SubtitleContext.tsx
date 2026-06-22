/**
 * Subtitle state — the user-visible caption currently rendered under the
 * aria portrait. Owned by SubtitleProvider so multiple components can write
 * (the SSE subtitle.chunk handler) and read (the MainStage caption box)
 * without prop-drilling through App.tsx.
 *
 * Modelled on Open-LLM-VTuber's `subtitle-context.tsx`; the shape here is
 * narrower because we don't ship Live2D lip animations off the subtitle.
 */
import { createContext, useContext, useState, ReactNode } from "react";

type SubtitleContextValue = {
  currentSubtitle: string;
  setCurrentSubtitle: (value: string | ((prev: string) => string)) => void;
  clearSubtitle: () => void;
};

const SubtitleContext = createContext<SubtitleContextValue | null>(null);

export function SubtitleProvider({ children }: { children: ReactNode }) {
  const [currentSubtitle, setCurrentSubtitle] = useState("");
  const clearSubtitle = () => setCurrentSubtitle("");
  return (
    <SubtitleContext.Provider value={{ currentSubtitle, setCurrentSubtitle, clearSubtitle }}>
      {children}
    </SubtitleContext.Provider>
  );
}

export function useSubtitle(): SubtitleContextValue {
  const ctx = useContext(SubtitleContext);
  if (!ctx) throw new Error("useSubtitle must be used within <SubtitleProvider>");
  return ctx;
}
