/**
 * Toast / notification state. Wraps the existing ToastStack so any component
 * can call `notify("message", "error")` without prop-drilling.
 *
 * Toast auto-dismiss timing matches the previous App.tsx behaviour
 * (error toasts linger longer than info/success).
 */
import { createContext, useCallback, useContext, useState, ReactNode } from "react";
import type { ToastMessage, ToastTone } from "../components/ToastStack";

let _toastCounter = 0;
function makeToastId(): string {
  return `toast-${++_toastCounter}-${Date.now()}`;
}

type ToastContextValue = {
  toasts: ToastMessage[];
  notify: (message: string, tone?: ToastTone) => void;
  dismissToast: (id: string) => void;
};

const ToastContext = createContext<ToastContextValue | null>(null);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback((message: string, tone: ToastTone = "info") => {
    const id = makeToastId();
    setToasts((prev) => [...prev.slice(-2), { id, tone, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, tone === "error" ? 5200 : 3600);
  }, []);

  return (
    <ToastContext.Provider value={{ toasts, notify, dismissToast }}>
      {children}
    </ToastContext.Provider>
  );
}

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) throw new Error("useToast must be used within <ToastProvider>");
  return ctx;
}
