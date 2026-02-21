#include "param.h"
#include "types.h"
#include "memlayout.h"
#include "elf.h"
#include "riscv.h"
#include "defs.h"
#include "spinlock.h"
#include "proc.h"
#include "fs.h"

/*
 * the kernel's page table.
 */
pagetable_t kernel_pagetable;

extern char etext[];  // kernel.ld sets this to end of kernel code.

extern char trampoline[]; // trampoline.S

// Make a direct-map page table for the kernel.
pagetable_t
kvmmake(void)
{
  pagetable_t kpgtbl;

  kpgtbl = (pagetable_t) kalloc();
  memset(kpgtbl, 0, PGSIZE);

  // uart registers
  kvmmap(kpgtbl, UART0, UART0, PGSIZE, PTE_R | PTE_W);

  // virtio mmio disk interface
  kvmmap(kpgtbl, VIRTIO0, VIRTIO0, PGSIZE, PTE_R | PTE_W);

#ifdef LAB_NET
  // PCI-E ECAM (configuration space), for pci.c
  kvmmap(kpgtbl, 0x30000000L, 0x30000000L, 0x10000000, PTE_R | PTE_W);

  // pci.c maps the e1000's registers here.
  kvmmap(kpgtbl, 0x40000000L, 0x40000000L, 0x20000, PTE_R | PTE_W);
#endif  

  // PLIC
  kvmmap(kpgtbl, PLIC, PLIC, 0x4000000, PTE_R | PTE_W);

  // map kernel text executable and read-only.
  kvmmap(kpgtbl, KERNBASE, KERNBASE, (uint64)etext-KERNBASE, PTE_R | PTE_X);

  // map kernel data and the physical RAM we'll make use of.
  kvmmap(kpgtbl, (uint64)etext, (uint64)etext, PHYSTOP-(uint64)etext, PTE_R | PTE_W);

  // map the trampoline for trap entry/exit to
  // the highest virtual address in the kernel.
  kvmmap(kpgtbl, TRAMPOLINE, (uint64)trampoline, PGSIZE, PTE_R | PTE_X);

  // allocate and map a kernel stack for each process.
  proc_mapstacks(kpgtbl);
  
  return kpgtbl;
}

// Initialize the kernel_pagetable, shared by all CPUs.
void
kvminit(void)
{
  kernel_pagetable = kvmmake();
}

// Switch the current CPU's h/w page table register to
// the kernel's page table, and enable paging.
void
kvminithart()
{
  // wait for any previous writes to the page table memory to finish.
  sfence_vma();

  w_satp(MAKE_SATP(kernel_pagetable));

  // flush stale entries from the TLB.
  sfence_vma();
}

// Return the address of the PTE in page table pagetable
// that corresponds to virtual address va.  If alloc!=0,
// create any required page-table pages.
//
// The risc-v Sv39 scheme has three levels of page-table
// pages. A page-table page contains 512 64-bit PTEs.
// A 64-bit virtual address is split into five fields:
//   39..63 -- must be zero.
//   30..38 -- 9 bits of level-2 index.
//   21..29 -- 9 bits of level-1 index.
//   12..20 -- 9 bits of level-0 index.
//    0..11 -- 12 bits of byte offset within the page.
// pagetable        → 目前這層 page table 的首地址（512個格子的陣列）
// PX(level, va)    → 從 va 取出這層對應的 index（0~511）
// pagetable[index] → 那個格子本身（pte_t，一個 64-bit 值）
// &pagetable[index]→ 那個格子的記憶體位址（pte_t*）

// #define PX(level, va) ((((uint64) (va)) >> PXSHIFT(level)) & PXMASK)

// 進入迴圈（level 從 2 往下）
// │
// ├─ 取得這層的格子 pte = &pagetable[PX(level, va)]
// │
// ├─ if(*pte & PTE_V)  → 格子有值
// │   │
// │   ├─ pagetable = PTE2PA(*pte)  → 準備往下一層走
// │   │
// │   └─ if(PTE_LEAF(*pte))  → 有R/W/X，是leaf
// │       └─ return pte  → 提早回傳（superpage）
// │
// └─ else  → 格子是空的
//     │
//     ├─ if(!alloc)  → 不允許建立新table
//     │   └─ return 0
//     │
//     └─ kalloc 失敗
//         └─ return 0
    
//     （成功）→ 建立新table，填進格子，繼續迴圈

// 迴圈結束（level == end）
// └─ return &pagetable[PX(level, va)]  → 回傳最終格子位址

// va 的 39 bits 分成四段：
// ┌─9bits─┬─9bits─┬─9bits─┬─12bits─┐
// │level2 │level1 │level0 │ offset │
// └───────┴───────┴───────┴────────┘
// level2 的 9 bits → 定位 level-2 table 的格子 → 得到 level-1 table 的地址
// level1 的 9 bits → 定位 level-1 table 的格子 → 得到 level-0 table 的地址
// level0 的 9 bits → 定位 level-0 table 的格子 → 得到實體頁的地址
// 最後 12 bits offset → 在實體頁內的偏移量 → 得到最終實體地址

pte_t *
walk(pagetable_t pagetable, uint64 va, uint64 alloc)
{
  if(va >= MAXVA)
    panic("walk");

  int level = 2;

  int end = alloc == SUPERPGSIZE ? 1 : 0;
  for(; level > end; level--) {
    pte_t *pte = &pagetable[PX(level, va)];
    if(*pte & PTE_V) {
      pagetable = (pagetable_t)PTE2PA(*pte);
#ifdef LAB_PGTBL
      if(PTE_LEAF(*pte)) {
        return pte;
      }
#endif
    } else {
      if(!alloc || (pagetable = (pde_t*)kalloc()) == 0)
        return 0;
      memset(pagetable, 0, PGSIZE);
      *pte = PA2PTE(pagetable) | PTE_V;
    }
  }
  return &pagetable[PX(level, va)];
}

// Look up a virtual address, return the physical address,
// or 0 if not mapped.
// Can only be used to look up user pages.
uint64
walkaddr(pagetable_t pagetable, uint64 va)
{
  pte_t *pte;
  uint64 pa;

  if(va >= MAXVA)
    return 0;

  pte = walk(pagetable, va, 0);
  if(pte == 0)
    return 0;
  if((*pte & PTE_V) == 0)
    return 0;
  if((*pte & PTE_U) == 0)
    return 0;
  pa = PTE2PA(*pte);
  return pa;
}


#if defined(LAB_PGTBL) || defined(SOL_MMAP) || defined(SOL_COW)
void
vmprint_walk(pagetable_t pagetable, int level, uint64 base_va)
{
  // there are 2^9 = 512 PTEs in a page table.
  for(int i = 0; i < 512; i++){
    pte_t pte = pagetable[i];
    if(pte & PTE_V){
      uint64 va = base_va + ((uint64)i << (9 * level + 12));
      uint64 pa = PTE2PA(pte);

      for(int j = 0; j < (3 - level); j++) {
        printf(" ..");
      }
      
      printf("%p: pte %p pa %p\n", (void *)va, (void *)pte, (void *)pa);
      if((pte & PTE_V) && (pte & (PTE_R|PTE_W|PTE_X)) == 0){
        vmprint_walk((pagetable_t)pa, level - 1, va);
      }
    } 
  }
}

void
vmprint(pagetable_t pagetable) {
  // your code here
  printf("page table %p\n", (void *)pagetable);
  vmprint_walk(pagetable, 2, 0);
}
#endif



// add a mapping to the kernel page table.
// only used when booting.
// does not flush TLB or enable paging.
void
kvmmap(pagetable_t kpgtbl, uint64 va, uint64 pa, uint64 sz, int perm)
{
  if(mappages(kpgtbl, va, sz, pa, perm) != 0)
    panic("kvmmap");
}

// Create PTEs for virtual addresses starting at va that refer to
// physical addresses starting at pa.
// va and size MUST be page-aligned.
// Returns 0 on success, -1 if walk() couldn't
// allocate a needed page-table page.

// pte_t *pte = walk(pagetable, va, 0);  // 找到格子位址
// uint64 pa = PTE2PA(*pte);             // 從格子內容取出 pa
// ```

// `PTE2PA` 做的事：
// ```
// *pte 的內容：
// ┌─10bits─┬─44bits(PPN)─┬─10bits(flags)─┐
// │  保留  │  實體頁號   │  R/W/X/V/U... │
// └────────┴─────────────┴───────────────┘

// PTE2PA(*pte) = (*pte >> 10) << 12
// // 取出中間44bits，左移12位，得到實體地址
// ```

// 所以完整流程：
// ```
// va → walk → pte* （格子位址）
//               ↓
//            *pte  （格子內容，64bit值）
//               ↓
//            PTE2PA（取出 pa）
//               ↓
//            pa + offset = 最終實體地址

int
mappages(pagetable_t pagetable, uint64 va, uint64 size, uint64 pa, int perm)
{
  uint64 a, last, pgsize;
  pte_t *pte;

  // int is_superpg = size >= SUPERPGSIZE && (va % SUPERPGSIZE) == 0;
  int is_superpg = (size == SUPERPGSIZE) && (va % SUPERPGSIZE == 0) && (pa % SUPERPGSIZE == 0);
  pgsize = is_superpg ? SUPERPGSIZE : PGSIZE;

  if((va % pgsize) != 0)
    panic("mappages: va not aligned");

  if((size % pgsize) != 0)
    panic("mappages: size not aligned");

  if(size == 0)
    panic("mappages: size");
  
  a = va;
  last = va + size - pgsize;
  for(;;){
    if((pte = walk(pagetable, a, pgsize)) == 0)
      return -1;
    if(*pte & PTE_V) // mappages 填的是最後一層的格子，指向實際資料頁，而 walk 的 else 填的是中間層的格子，指向下一層 table
      panic("mappages: remap");
    *pte = PA2PTE(pa) | perm | PTE_V;
    if(a == last)
      break;
    a += pgsize;
    pa += pgsize;
  }
  return 0;
}

// create an empty user page table.
// returns 0 if out of memory.
pagetable_t
uvmcreate()
{
  pagetable_t pagetable;
  pagetable = (pagetable_t) kalloc();
  if(pagetable == 0)
    return 0;
  memset(pagetable, 0, PGSIZE);
  return pagetable;
}

// Remove npages of mappings starting from va. va must be
// page-aligned. It's OK if the mappings don't exist.
// Optionally free the physical memory.
// uvmunmap(pagetable_t pagetable, uint64 va, uint64 npages, int do_free)

// a = 0xfff000
// 0xfff000 & ~0x1fffff
// = 0xfff000 & 0xffffffffffe00000
// = 0xe00000  ← superpage 起點

// 因為 SUPERPGSIZE = 2MB = 2^21，所以任何 superpage 的起始地址的低 21 位一定全是 0。
// superpage 起始地址都是 2MB 的倍數：
// 0x000000  = 0000 0000 0000 0000 0000 0
// 0x200000  = 0010 0000 0000 0000 0000 0
// 0x400000  = 0100 0000 0000 0000 0000 0
// 0x600000  = 0110 0000 0000 0000 0000 0
//               ↑                     ↑
//            高位不同            低21位全是0
// 所以把任意地址的低 21 位清零，就等於找到它所在的 superpage 起點：
// 0xfff000 = 1111 1111 1111 0000 0000 0
// 清低21位
// 0xe00000 = 1110 0000 0000 0000 0000 0  ← superpage 起點
// 同樣道理，PGROUNDDOWN 是清低 12 位（因為 PGSIZE = 4KB = 2^12），SUPERPGROUNDDOWN 是清低 21 位（因為 SUPERPGSIZE = 2MB = 2^21）。

static pte_t *
walk_level1(pagetable_t pagetable, uint64 va)
{
  pte_t *pte;
  // level 2
  pte = &pagetable[PX(2, va)];
  if(!(*pte & PTE_V)) return 0;
  pagetable = (pagetable_t)PTE2PA(*pte);
  // level 1
  pte = &pagetable[PX(1, va)];
  return pte;
}

void
uvmunmap(pagetable_t pagetable, uint64 va, uint64 size, int do_free)
{
  // printf("uvmunmap va=%p size=%ld\n", (void *)va, size);
  uint64 a;
  pte_t *pte;
  uint64 sz = PGSIZE;

  if((va % PGSIZE) != 0)
    panic("uvmunmap: not aligned");

  for(a = va; a < va + size; a += sz){
    sz = PGSIZE;

    if((pte = walk(pagetable, a, 0)) == 0) // leaf page table entry allocated?
      continue;
    if((*pte & PTE_V) == 0)  // has physical page been allocated?
      continue;
    if(PTE_FLAGS(*pte) == PTE_V)
      panic("uvmunmap: not a leaf");

    uint64 pa = PTE2PA(*pte);
    // int is_superpg = (*pte & (PTE_R|PTE_W|PTE_X)) && (pa % SUPERPGSIZE == 0);
    // sz = is_superpg ? SUPERPGSIZE : PGSIZE;
    pte_t *l1pte = walk_level1(pagetable, a);
    int is_superpg = (l1pte != 0) && (pte == l1pte) && (*pte & (PTE_R|PTE_W|PTE_X));

    if(is_superpg) {
      if(a % SUPERPGSIZE == 0) {
        // a 對齊：完整釋放
        sz = SUPERPGSIZE;
        if(do_free)
          superfree((void*)pa);
        *pte = 0;
        continue;
      } else {
        // a 不對齊：落在 superpage 中間，需要 demote
        uint64 sup_va_base = a & ~((uint64)SUPERPGSIZE - 1);
        // printf("demote: a=%p sup_va_base=%p pa=%p\n", (void*)a, (void*)sup_va_base, (void*)pa);
        uint flags = PTE_FLAGS(*pte);
        *pte = 0;

        for(int j = 0; j < 512; j++) {
          char *newpg = kalloc();
          if(newpg == 0)
            panic("uvmunmap demote: oom");
          memmove(newpg, (char*)(pa + j * PGSIZE), PGSIZE);
          // printf("demote mappages: va=%p\n", (void*)(sup_va_base + j * PGSIZE));
          if(mappages(pagetable, sup_va_base + j * PGSIZE,
                      PGSIZE, (uint64)newpg, flags) != 0)
            panic("uvmunmap demote: mappages");
        }
        superfree((void*)pa);

        sz = PGSIZE;
        pte = walk(pagetable, a, 0);
        if(pte == 0 || !(*pte & PTE_V))
          panic("uvmunmap demote: no pte");
        if(do_free)
          kfree((void*)PTE2PA(*pte));
        *pte = 0;
        continue;
      }
    }

    // ordinary pg
    if(do_free){
      kfree((void*)pa);
    }
    *pte = 0;
  }
}


// Allocate PTEs and physical memory to grow process from oldsz to
// newsz, which need not be page aligned.  Returns new size or 0 on error.
uint64
uvmalloc(pagetable_t pagetable, uint64 oldsz, uint64 newsz, int xperm)
{
  char *mem;
  uint64 a; // va
  uint64 sz; // 2MB will exceed int range

  if(newsz < oldsz)
    return oldsz;

  oldsz = PGROUNDUP(oldsz);
  for(a = oldsz; a < newsz; a += sz){
    if((a % SUPERPGSIZE == 0) && (newsz - a) >= SUPERPGSIZE) {
      sz = SUPERPGSIZE;
      mem = superalloc();
    } else {
      sz = PGSIZE;
      mem = kalloc();
    }
    if(mem == 0){
      uvmdealloc(pagetable, a, oldsz);
      return 0;
    }
#ifndef LAB_SYSCALL
    memset(mem, 0, sz);
 #endif
    if(mappages(pagetable, a, sz, (uint64)mem, PTE_R|PTE_U|xperm) != 0){
      if(sz == SUPERPGSIZE) {
        superfree(mem);
      } else {
        kfree(mem);
      }
      uvmdealloc(pagetable, a, oldsz);
      return 0;
    }
  }
  return newsz;
}

// Deallocate user pages to bring the process size from oldsz to
// newsz.  oldsz and newsz need not be page-aligned, nor does newsz
// need to be less than oldsz.  oldsz can be larger than the actual
// process size.  Returns the new process size.

// **demote 是什麼：**

// 把一個 2MB superpage 拆成 512 個普通 4KB 頁的操作。

// 當你要釋放 superpage 的一部分時（例如只釋放最後一頁），不能直接釋放整個 superpage，所以需要先 demote：
// demote 前：
// level-1 → 一個 2MB superpage leaf PTE

// demote 後：
// level-1 → 指向 level-0 table
// level-0 → 512 個普通頁的 PTE

// 然後才能釋放其中某幾頁

uint64
uvmdealloc(pagetable_t pagetable, uint64 oldsz, uint64 newsz)
{
  if(newsz >= oldsz)
    return oldsz;
  if(PGROUNDUP(newsz) < PGROUNDUP(oldsz)){
    // int npages = (PGROUNDUP(oldsz) - PGROUNDUP(newsz)) / PGSIZE;
    uint64 del_size = (PGROUNDUP(oldsz) - PGROUNDUP(newsz));
    // uvmunmap(pagetable, PGROUNDUP(newsz), npages, 1);
    uvmunmap(pagetable, PGROUNDUP(newsz), del_size, 1);
  }

  return newsz;
}

// Recursively free page-table pages.
// All leaf mappings must already have been removed.
void
freewalk(pagetable_t pagetable)
{
  // there are 2^9 = 512 PTEs in a page table.
  for(int i = 0; i < 512; i++){
    pte_t pte = pagetable[i];
    if((pte & PTE_V) && (pte & (PTE_R|PTE_W|PTE_X)) == 0){
      // this PTE points to a lower-level page table.
      uint64 child = PTE2PA(pte);
      freewalk((pagetable_t)child);
      pagetable[i] = 0;
    } else if(pte & PTE_V){
      // backtrace();
      panic("freewalk: leaf");
    }
  }
  kfree((void*)pagetable);
}

// Free user memory pages,
// then free page-table pages.
void
uvmfree(pagetable_t pagetable, uint64 sz)
{
  if(sz > 0)
    // uvmunmap(pagetable, 0, PGROUNDUP(sz)/PGSIZE, 1);
    uvmunmap(pagetable, 0, PGROUNDUP(sz), 1);
  freewalk(pagetable);
}

// Given a parent process's page table, copy
// its memory into a child's page table.
// Copies both the page table and the
// physical memory.
// returns 0 on success, -1 on failure.
// frees any allocated pages on failure.
int
uvmcopy(pagetable_t old, pagetable_t new, uint64 sz)
{
  pte_t *pte;
  uint64 pa, i;
  uint flags;
  char *mem;
  uint64 szinc = PGSIZE;

  for(i = 0; i < sz; i += szinc){
    if((pte = walk(old, i, 0)) == 0)
      continue;
    if((*pte & PTE_V) == 0) {
      continue;
    }
    // szinc = PGSIZE;
    pa = PTE2PA(*pte);
    flags = PTE_FLAGS(*pte);

    int is_superpg = (*pte & (PTE_R|PTE_W|PTE_X)) && (i % SUPERPGSIZE == 0) && (pa % SUPERPGSIZE == 0);
    szinc = is_superpg ? SUPERPGSIZE : PGSIZE;

    if((mem = is_superpg ? superalloc() : kalloc()) == 0)
      goto err;
    // memmove(mem, (char*)pa, PGSIZE);
    memmove(mem, (char*)pa, szinc);
    if(mappages(new, i, szinc, (uint64)mem, flags) != 0){
      if(is_superpg) {
        superfree(mem);
      } else {
        kfree(mem);
      }
      goto err;
    }
  }
  return 0;

 err:
  // uvmunmap(new, 0, i / PGSIZE, 1);
  uvmunmap(new, 0, i, 1);
  return -1;
}

// mark a PTE invalid for user access.
// used by exec for the user stack guard page.
void
uvmclear(pagetable_t pagetable, uint64 va)
{
  pte_t *pte;
  
  pte = walk(pagetable, va, 0);
  if(pte == 0)
    panic("uvmclear");
  *pte &= ~PTE_U;
}

// Copy from kernel to user.
// Copy len bytes from src to virtual address dstva in a given page table.
// Return 0 on success, -1 on error.
int
copyout(pagetable_t pagetable, uint64 dstva, char *src, uint64 len)
{
  uint64 n, va0, pa0;
  pte_t *pte;

  while(len > 0){
    va0 = PGROUNDDOWN(dstva);
    if (va0 >= MAXVA)
      return -1;

    pa0 = walkaddr(pagetable, va0);
    if(pa0 == 0) {
      if((pa0 = vmfault(pagetable, va0, 0)) == 0) {
        return -1;
      }
    }

    if((pte = walk(pagetable, va0, 0)) == 0) {
      // printf("copyout: pte should exist %lx %ld\n", dstva, len);
      return -1;
    }


    // forbid copyout over read-only user text pages.
    if((*pte & PTE_W) == 0)
      return -1;
    
    n = PGSIZE - (dstva - va0);
    if(n > len)
      n = len;
    memmove((void *)(pa0 + (dstva - va0)), src, n);

    len -= n;
    src += n;
    dstva = va0 + PGSIZE;
  }
  return 0;
}

// Copy from user to kernel.
// Copy len bytes to dst from virtual address srcva in a given page table.
// Return 0 on success, -1 on error.
int
copyin(pagetable_t pagetable, char *dst, uint64 srcva, uint64 len)
{
  uint64 n, va0, pa0;
  
  while(len > 0){
    va0 = PGROUNDDOWN(srcva);
    pa0 = walkaddr(pagetable, va0);
    if(pa0 == 0) {
      if((pa0 = vmfault(pagetable, va0, 0)) == 0) {
        return -1;
      }
    }
    n = PGSIZE - (srcva - va0);
    if(n > len)
      n = len;
    memmove(dst, (void *)(pa0 + (srcva - va0)), n);

    len -= n;
    dst += n;
    srcva = va0 + PGSIZE;
  }
  return 0;
}

// Copy a null-terminated string from user to kernel.
// Copy bytes to dst from virtual address srcva in a given page table,
// until a '\0', or max.
// Return 0 on success, -1 on error.
int
copyinstr(pagetable_t pagetable, char *dst, uint64 srcva, uint64 max)
{
  uint64 n, va0, pa0;
  int got_null = 0;

  while(got_null == 0 && max > 0){
    va0 = PGROUNDDOWN(srcva);
    pa0 = walkaddr(pagetable, va0);
    if(pa0 == 0)
      return -1;
    n = PGSIZE - (srcva - va0);
    if(n > max)
      n = max;

    char *p = (char *) (pa0 + (srcva - va0));
    while(n > 0){
      if(*p == '\0'){
        *dst = '\0';
        got_null = 1;
        break;
      } else {
        *dst = *p;
      }
      --n;
      --max;
      p++;
      dst++;
    }

    srcva = va0 + PGSIZE;
  }
  if(got_null){
    return 0;
  } else {
    return -1;
  }
}




// allocate and map user memory if process is referencing a page
// that was lazily allocated in sys_sbrk().
// returns 0 if va is invalid or already mapped, or if
// out of physical memory, and physical address if successful.
uint64
vmfault(pagetable_t pagetable, uint64 va, int read)
{
  uint64 mem;
  struct proc *p = myproc();
  

  if (va >= p->sz)
    return 0;
  va = PGROUNDDOWN(va);
  if(ismapped(pagetable, va)) {
    return 0;
  }
  mem = (uint64) kalloc();
  if(mem == 0)
    return 0;
  memset((void *) mem, 0, PGSIZE);
  if (mappages(p->pagetable, va, PGSIZE, mem, PTE_W|PTE_U|PTE_R) != 0) {
    kfree((void *)mem);
    return 0;
  }
  return mem;
}

int
ismapped(pagetable_t pagetable, uint64 va) {
  pte_t *pte = walk(pagetable, va, 0);
  if (pte == 0) {
    return 0;
  }
  if (*pte & PTE_V){
    return 1;
  }
  return 0;
}



#ifdef LAB_PGTBL
pte_t*
pgpte(pagetable_t pagetable, uint64 va) {
  return walk(pagetable, va, 0);
}
#endif
