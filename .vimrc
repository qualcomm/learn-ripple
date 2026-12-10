" Coding-friendly Vim defaults; no external plugins required.
set nocompatible
filetype plugin indent on
syntax enable

" Appearance and navigation.
set number
set cursorline
set background=dark
if has('termguicolors') && ($COLORTERM ==# 'truecolor' || $COLORTERM ==# '24bit')
  set termguicolors
endif
colorscheme desert
set laststatus=2
set ruler
set showcmd
set showmode
set showmatch
set scrolloff=5
set sidescrolloff=8
set nowrap
" Let the terminal handle mouse selection/copy; enable Vim mouse mode manually
" with :set mouse=a when you need in-editor mouse interaction.
set mouse=
set splitbelow
set splitright
set statusline=%f\ %h%m%r%=%y\ \ %l:%c\ \ %p%%

" Indentation defaults; language-specific rules can override these.
set tabstop=4
set softtabstop=4
set shiftwidth=4
set expandtab
set autoindent
set backspace=indent,eol,start

" Search and completion.
set incsearch
set hlsearch
set ignorecase
set smartcase
set wildmenu
set wildmode=longest:full,full
set completeopt=menuone,noselect
set hidden

" Use the desktop clipboard when available. Headless Vim is often built without
" +clipboard, so send each yank to the host terminal with OSC 52 instead.
if has('clipboard') && (!empty($DISPLAY) || !empty($WAYLAND_DISPLAY))
  set clipboard=unnamedplus
else
  function! s:copy_yank_to_terminal() abort
    if get(v:event, 'operator', '') !=# 'y'
      return
    endif

    let l:text = join(getreg('"', 1, 1), "\n")
    let l:encoded = system('base64 -w0', l:text)
    if v:shell_error == 0
      let l:encoded = substitute(l:encoded, '\n', '', 'g')
      call writefile(["\x1b]52;c;" . l:encoded . "\x07"], '/dev/tty', 'b')
    endif
  endfunction

  augroup vim_terminal_clipboard
    autocmd!
    autocmd TextYankPost * call s:copy_yank_to_terminal()
  augroup END
endif

" Keep undo history between editing sessions in a private directory.
if has('persistent_undo')
  let s:undo_dir = expand('~/.vim/undo')
  if !isdirectory(s:undo_dir)
    call mkdir(s:undo_dir, 'p', 0700)
  endif
  let &undodir = s:undo_dir
  set undofile
endif

" Space is the shortcut prefix (normal mode only).
let mapleader = ' '
nnoremap <leader>w :write<CR>
nnoremap <leader>e :Lexplore<CR>
nnoremap <leader>h :nohlsearch<CR>
nnoremap <F2> :set relativenumber!<CR>