/**
 * Generic localStorage-backed state hook — `useState` + automatic write-through.
 *
 * Replaces the per-setting `useEffect(() => { localStorage.setItem(KEY, value) })`
 * blocks that used to clutter App.tsx. Each call site declares the key and
 * (optional) serializer/deserializer; the rest matches React's useState API.
 *
 * Modelled on the encapsulation pattern Open-LLM-VTuber uses for its
 * `usePersistedConfig` analog (per-setting localStorage isolation, not a
 * single blob — so cleared keys don't drag others with them).
 */
import { useEffect, useState } from "react";

type SerDe<T> = {
  serialize?: (v: T) => string;
  deserialize?: (raw: string) => T;
};

const _defaultSer = <T,>(v: T): string => (typeof v === "string" ? (v as unknown as string) : JSON.stringify(v));
const _defaultDe = <T,>(raw: string): T => {
  try {
    return JSON.parse(raw) as T;
  } catch {
    return raw as unknown as T;
  }
};

export function usePersistedState<T>(
  storageKey: string,
  defaultValue: T,
  serde: SerDe<T> = {},
): [T, React.Dispatch<React.SetStateAction<T>>] {
  const serialize = serde.serialize ?? _defaultSer;
  const deserialize = serde.deserialize ?? _defaultDe;

  const [value, setValue] = useState<T>(() => {
    try {
      const raw = window.localStorage.getItem(storageKey);
      if (raw === null) return defaultValue;
      return deserialize(raw);
    } catch {
      return defaultValue;
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(storageKey, serialize(value));
    } catch {
      /* ignore */
    }
  }, [storageKey, value, serialize]);

  return [value, setValue];
}
