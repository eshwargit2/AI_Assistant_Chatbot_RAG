import {
  Link,
  NavLink,
  Outlet,
  useLocation,
  useNavigate,
} from 'react-router-dom'
import { useWorkspace } from '../context/useWorkspace'
import Icon from './Icon'

const PAGE_LABELS = {
  '/dashboard': 'Dashboard',
  '/upload': 'PDF Upload',
  '/chat': 'Chat',
  '/conversations': 'Conversations',
  '/library': 'PDF Library',
}

export default function AppLayout() {
  const {
    theme,
    toggleTheme,
    documents,
    conversations,
    startFreshConversation,
  } = useWorkspace()

  const { pathname } = useLocation()
  const navigate = useNavigate()
  const pageTitle = PAGE_LABELS[pathname] ?? 'Workspace'
  const isChatRoute = pathname === '/chat'

  function handleOpenNewChat(event) {
    event.preventDefault()
    startFreshConversation()
    navigate('/chat')
  }

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-[#f8f9fc] text-[#11131c] dark:bg-[#090b10] dark:text-slate-100">
      {/* Static Left Sidebar */}
      <aside className="hidden w-60 shrink-0 flex-col border-r border-white/[0.06] bg-[#0f111a] px-4 py-5 text-slate-300 md:flex">
        <Link
          to="/"
          className="font-display mb-8 inline-flex items-center gap-2.5 px-2 text-lg font-bold tracking-tight text-white no-underline"
        >
          <span className="grid size-8 place-items-center rounded-xl bg-gradient-to-br from-[#4f46e5] to-[#312e81] text-white">
            <Icon name="book" size={16} />
          </span>
          <span>pagewise</span>
        </Link>

        <p className="mb-2 px-2 text-[11px] font-semibold tracking-wider text-slate-500 uppercase">
          Menu
        </p>
        <nav aria-label="Main navigation" className="flex flex-1 flex-col gap-1">
          <NavLink
            to="/dashboard"
            className={({ isActive }) =>
              `flex h-10 items-center gap-3 rounded-xl px-3 text-[13px] font-medium no-underline transition ${
                isActive
                  ? 'bg-white/10 text-white'
                  : 'text-slate-400 hover:bg-white/[0.05] hover:text-white'
              }`
            }
          >
            <Icon name="dashboard" size={17} />
            <span>Dashboard</span>
          </NavLink>

          <NavLink
            to="/upload"
            className={({ isActive }) =>
              `flex h-10 items-center gap-3 rounded-xl px-3 text-[13px] font-medium no-underline transition ${
                isActive
                  ? 'bg-white/10 text-white'
                  : 'text-slate-400 hover:bg-white/[0.05] hover:text-white'
              }`
            }
          >
            <Icon name="upload" size={17} />
            <span>PDF Upload</span>
          </NavLink>

          <NavLink
            to="/chat"
            onClick={handleOpenNewChat}
            className={({ isActive }) =>
              `flex h-10 items-center gap-3 rounded-xl px-3 text-[13px] font-medium no-underline transition ${
                isActive
                  ? 'bg-white/10 text-white'
                  : 'text-slate-400 hover:bg-white/[0.05] hover:text-white'
              }`
            }
          >
            <Icon name="chat" size={17} />
            <span>Chat</span>
          </NavLink>

          <NavLink
            to="/conversations"
            className={({ isActive }) =>
              `flex h-10 items-center gap-3 rounded-xl px-3 text-[13px] font-medium no-underline transition ${
                isActive
                  ? 'bg-white/10 text-white'
                  : 'text-slate-400 hover:bg-white/[0.05] hover:text-white'
              }`
            }
          >
            <Icon name="messages" size={17} />
            <span className="flex-1">Conversations</span>
            <span className="rounded-md bg-white/10 px-1.5 py-0.5 font-mono text-[11px] text-slate-200">
              {conversations.length}
            </span>
          </NavLink>

          <NavLink
            to="/library"
            className={({ isActive }) =>
              `flex h-10 items-center gap-3 rounded-xl px-3 text-[13px] font-medium no-underline transition ${
                isActive
                  ? 'bg-white/10 text-white'
                  : 'text-slate-400 hover:bg-white/[0.05] hover:text-white'
              }`
            }
          >
            <Icon name="layers" size={17} />
            <span className="flex-1">PDF Library</span>
            <span className="rounded-md bg-white/10 px-1.5 py-0.5 font-mono text-[11px] text-slate-200">
              {documents.length}
            </span>
          </NavLink>
        </nav>

        <div className="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-white">
            <Icon name="lock" size={14} className="text-amber-300" />
            <span>Scoped PDF privacy</span>
          </div>
          <p className="mb-0 mt-1.5 text-xs leading-relaxed text-slate-400">
            Keep sensitive files locked to one chat or share across your studio.
          </p>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200 bg-white px-4 sm:px-6 dark:border-slate-800 dark:bg-[#111420]">
          <div className="flex items-center gap-3">
            <Link
              to="/"
              className="font-display inline-flex items-center gap-2 text-base font-bold text-[#11131c] no-underline md:hidden dark:text-white"
            >
              <span className="grid size-7 place-items-center rounded-lg bg-gradient-to-br from-[#4f46e5] to-[#312e81] text-white">
                <Icon name="book" size={14} />
              </span>
              <span>pagewise</span>
            </Link>
            <span className="hidden text-sm font-semibold text-[#11131c] md:inline dark:text-white">
              {pageTitle}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={
                theme === 'dark'
                  ? 'Switch to light theme'
                  : 'Switch to dark theme'
              }
              title={
                theme === 'dark'
                  ? 'Switch to light theme'
                  : 'Switch to dark theme'
              }
              className="grid size-8 place-items-center rounded-lg border border-slate-200 bg-white text-slate-700 transition hover:bg-slate-50 dark:border-slate-700/80 dark:bg-[#161a29] dark:text-slate-200 dark:hover:bg-[#1e2336]"
            >
              <Icon
                name="contrast"
                size={16}
                className={`transition-transform duration-300 ${
                  theme === 'dark' ? 'rotate-180 text-indigo-400' : ''
                }`}
              />
            </button>

            {!isChatRoute && (
              <Link
                to="/chat"
                className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#4338ca] px-3 text-xs font-semibold text-white no-underline transition hover:bg-[#3730a3] dark:bg-indigo-600 dark:hover:bg-indigo-500"
              >
                <Icon name="chat" size={14} />
                <span>Open chat</span>
              </Link>
            )}
          </div>
        </header>

        <main
          className={`min-h-0 flex-1 ${
            isChatRoute
              ? 'flex flex-col overflow-hidden pb-16 md:pb-0'
              : 'overflow-y-auto px-4 pb-24 pt-6 sm:px-6 lg:px-8 md:pb-10 custom-scrollbar'
          }`}
        >
          <Outlet />
        </main>
      </div>

      {/* Static Mobile Bottom Nav */}
      <nav
        aria-label="Mobile navigation"
        className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t border-slate-200 bg-white/95 px-1 py-1.5 backdrop-blur-md md:hidden dark:border-slate-800 dark:bg-[#111420]/95"
      >
        {[
          { to: '/dashboard', label: 'Dashboard', icon: 'dashboard' },
          { to: '/upload', label: 'Upload', icon: 'upload' },
          { to: '/chat', label: 'Chat', icon: 'chat' },
          { to: '/conversations', label: 'Chats', icon: 'messages' },
          { to: '/library', label: 'Library', icon: 'layers' },
        ].map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            onClick={item.to === '/chat' ? handleOpenNewChat : undefined}
            className={({ isActive }) =>
              `flex flex-col items-center justify-center gap-0.5 rounded-lg py-1.5 text-[10px] font-medium no-underline ${
                isActive
                  ? 'text-[#4338ca] dark:text-indigo-400'
                  : 'text-slate-500 dark:text-slate-400'
              }`
            }
          >
            <Icon name={item.icon} size={16} />
            <span>{item.label}</span>
          </NavLink>
        ))}
      </nav>
    </div>
  )
}
