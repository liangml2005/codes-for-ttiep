function [G,iter,err,rres,flag]=tt_inv_eigen_1(eigenvalues,eigenvectors,G,r,alpha,tol,kmax)
% This is the procedure for the Tensor INVerse EIGENvalue problem
% of the tensor A \in R^{[m,n]} in tt-format
%  Ax^{m-1}=lambda*x with given L eigenpairs
% x: given eigenvector
% G: initial tt-core of A:
% G1(G2*x)...(Gm*x)=lambda*x
% alpha: Proximal point parameter
global m n L
flag=0;
rres=[];

b1L=zeros(n,L);  % [lambda_j*x_j^{[m-1]},,,,,]
for t=1:L
    eigv=ones(n,1); % right-hand lamba_j*x_j^[m-1]
    for i=1:m-1
        eigv=eigv.*eigenvectors{t};
    end
    b1L(:,t)=eigenvalues(t)*eigv;
end
b1L;           %for i=1
b2L=reshape(b1L,L*n,1);  %for i=2:m

for k=1:kmax
    k
    res0=0;       % original residual
    for t=1:L
        z=double(G{m})*eigenvectors{t};
    for j=m-1:-1:2
        z=double(ttv(G{j},{eigenvectors{t},z},[2,3]));
    end
    z=double(squeeze(G{1}))*z;
    zz=z-b1L(:,t);
    res0=res0+norm(zz)^2;
    end
    res0=sqrt(res0); % residual sqrt(res1^2+...+resL^2)
   
    G1=core_Gi4_smw(G,r,eigenvectors,b1L,b2L,alpha);    
    res1=0;
    for t=1:L
        z=double(G1{m})*eigenvectors{t};
        for j=m-1:-1:2
            z=double(ttv(G1{j},{eigenvectors{t},z},[2,3]));
        end
        z=double(squeeze(G1{1}))*z;
        zz=z-b1L(:,t);
        res1=res1+norm(zz)^2;
    end
    res1=sqrt(res1); % residual sqrt(res1^2+...+resL^2)  
    
    %check the stopping criteria
    err=abs(res0-res1)/res0;
    %err=res0-res1;  %前后两次残差的相对误差，err递减！！！
    rres(k,1)=log(err); % err; %
    if err<tol
        iter=k;
        return
    else    
    G=G1;
    end
    k=k+1;
end
iter=k;
flag=1;