import React, { createContext, useCallback, useContext, useMemo, useState } from 'react';
import type { Locale } from '../types/protocol';
import type { I18nContextValue, TranslationDict } from './types';
import { en } from './en';
import { zh } from './zh';

export const LOCALE_STORAGE_KEY = 'unstrung.locale';

const DICTIONARIES: Record<Locale, TranslationDict> = {
  'zh-CN': zh,
  'en-US': en,
};

function readInitialLocale(): Locale {
  if (typeof window !== 'undefined') {
    const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    if (saved === 'zh-CN' || saved === 'en-US') {
      return saved;
    }
    const nav = window.navigator.language.toLowerCase();
    if (nav.startsWith('en')) return 'en-US';
  }
  return 'zh-CN';
}

const I18nContext = createContext<I18nContextValue | null>(null);

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [locale, setLocaleState] = useState<Locale>(readInitialLocale);

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next);
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(LOCALE_STORAGE_KEY, next);
    }
  }, []);

  const value = useMemo<I18nContextValue>(
    () => ({
      locale,
      setLocale,
      t: DICTIONARIES[locale],
    }),
    [locale, setLocale],
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
};

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error('useI18n must be used inside I18nProvider');
  }
  return ctx;
}
